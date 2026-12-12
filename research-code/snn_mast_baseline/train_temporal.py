"""Train independent temporal, same-cache statistics and frozen semantic heads."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import auc
from model import Detector, validate_atan_backward
from run import audit_rows, digest


ARMS = ("continuous", "atan", "rectangular", "scaled", "statistics", "semantic")
FACTORIAL_ARMS = ("i0d0", "i0d1", "i1d0", "i1d1")


def make_scoring_model(arm, data, scale, *, readout="ema", bypass_transform=False, depth=8, block_output_scale=1.0, block_qkv_scale=1.0, block_offset=0.0, atan_backward="torch"):
    if arm == "statistics":
        return nn.Sequential(nn.Linear(112, 256), nn.GELU(), nn.Linear(256, 1))
    if arm == "semantic":
        return nn.Sequential(nn.Linear(data["video"].shape[-1], 256), nn.GELU(), nn.Linear(256, 1))
    factorial = arm in FACTORIAL_ARMS
    return Detector(integrate=arm.startswith("i1") if factorial else True,
                    discrete=arm.endswith("d1") if factorial else arm != "continuous",
                    video_dim=data["video"].shape[-1],
                    block_surrogate="rectangular" if arm == "rectangular" else "atan",
                    block_scale=scale if arm == "scaled" or factorial else 1.0,
                    readout=readout, bypass_transform=bypass_transform, depth=depth,
                    block_output_scale=block_output_scale, block_qkv_scale=block_qkv_scale,
                    block_offset=block_offset, atan_backward=atan_backward)


def score_batch(arm, model, data, indices, device):
    if arm in {"statistics", "semantic"}:
        return model(data[arm][indices].to(device)).squeeze(-1)
    temporal, _ = model.temporal_features(data["residual"][indices].to(device))
    return model.auxiliary_head(temporal).squeeze(-1)


def statistic_features(residual):
    result = []
    for batch in residual.split(256):
        grid = batch.float().flatten(3)
        result.append(torch.cat((grid.mean(-1), grid.std(-1, unbiased=False)), -1).flatten(1))
    return torch.cat(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", choices=ARMS + FACTORIAL_ARMS, nargs="+", default=ARMS)
    parser.add_argument("--readout", choices=("ema", "positions", "unordered", "token_mean"), default="ema")
    parser.add_argument("--bypass-transform", action="store_true")
    parser.add_argument("--depth", type=int, choices=(0, 8), default=8)
    parser.add_argument("--train-generator", help="train with reals and this generator only")
    parser.add_argument("--order-seed", type=int, help="score held-out residuals with positions 1–7 permuted")
    parser.add_argument("--block-rates", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--train-repeats-per-epoch", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--block-output-scale", type=float, default=1.0)
    parser.add_argument("--block-qkv-scale", type=float, default=1.0)
    parser.add_argument("--block-offset", type=float, default=0.0)
    parser.add_argument('--atan-backward', choices=('torch', 'triton'), default='torch')
    args = parser.parse_args()
    validate_atan_backward(args.atan_backward, args.device)
    if (args.epochs < 1 or (args.max_updates is not None and args.max_updates < 1)
            or args.train_repeats_per_epoch < 1):
        parser.error("training budgets must be positive")
    torch.set_num_threads(2)
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    rows = data["rows"]
    audit_rows(rows)
    if "statistics" in args.arms:
        data["statistics"] = statistic_features(data["residual"])
    if "semantic" in args.arms:
        data["semantic"] = data["video"]
    selected = [(i, row) for i, row in enumerate(rows) if row["condition"] == "original"]
    train = torch.tensor([i for i, row in selected if row["split"] == "train" and
                          (args.train_generator is None or row["label"] == 0 or
                           row["generator"] == args.train_generator)])
    if args.train_generator is not None and not any(r['generator'] == args.train_generator
                                                     for _, r in selected):
        raise ValueError('requested generator is absent')
    cal = [i for i, row in selected if row["split"] == "calibration" and row["label"] == 0]
    scored = [i for i, row in selected if row["split"] != "train"]
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    if set(labels[train].tolist()) != {0, 1} or not cal:
        raise ValueError("expected both training classes and a real calibration split")
    args.output.mkdir(parents=True, exist_ok=False)
    cache_hash = digest(args.cache)
    for arm in args.arms:
        torch.manual_seed(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        model = make_scoring_model(arm, data, args.scale, readout=args.readout,
                                   bypass_transform=args.bypass_transform, depth=args.depth,
                                   block_output_scale=args.block_output_scale,
                                   block_qkv_scale=args.block_qkv_scale, block_offset=args.block_offset,
                                   atan_backward=args.atan_backward).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        started = perf_counter()
        updates = 0
        loss_history = []
        track_blocks = args.block_rates and args.depth > 0 and not args.bypass_transform and arm not in {"semantic", "statistics"}
        train_block_sum = torch.zeros(args.depth, device=args.device) if track_blocks else None
        eval_block_sum = torch.zeros_like(train_block_sum) if track_blocks else None
        train_activity_rows = 0
        eval_activity_rows = 0
        for epoch in range(args.epochs):
            for _ in range(args.train_repeats_per_epoch):
                order = train[torch.randperm(len(train), generator=generator)]
                for group in order.split(64):
                    optimizer.zero_grad(set_to_none=True)
                    group_losses = []
                    for batch in group.split(8):
                        if track_blocks:
                            temporal, observed = model.temporal_features(data['residual'][batch].to(args.device),
                                                                          block_rates=True)
                            prediction = model.auxiliary_head(temporal).squeeze(-1)
                            train_block_sum += observed['block_nonzero'].sum(0)
                            train_activity_rows += len(batch)
                        else:
                            prediction = score_batch(arm, model, data, batch, args.device)
                        target = labels[batch].to(args.device)
                        loss = F.binary_cross_entropy_with_logits(prediction, target, reduction="sum") / len(group)
                        group_losses.append(loss.detach())
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    updates += 1
                    if updates == 1 or updates % 100 == 0:
                        entry = dict(update=updates, loss=torch.stack(group_losses).sum().item(),
                                     seconds=round(perf_counter() - started, 2))
                        loss_history.append(entry)
                        print(json.dumps(dict(arm=arm, epoch=epoch + 1, **entry)), flush=True)
                    if updates == args.max_updates:
                        break
                if updates == args.max_updates:
                    break
            scheduler.step()
            if updates == args.max_updates:
                break
        training_seconds = perf_counter() - started
        scores = {}
        shuffled_scores = {}
        shuffle_order = None
        if args.order_seed is not None:
            order_rng = torch.Generator().manual_seed(args.order_seed)
            tail_order = torch.rand((len(rows), 7), generator=order_rng).argsort(dim=1) + 1
            shuffle_order = torch.cat((torch.zeros((len(rows), 1), dtype=torch.long), tail_order), dim=1)
        with torch.inference_mode():
            model.eval()
            for batch in torch.tensor(scored).split(8):
                if track_blocks:
                    temporal, observed = model.temporal_features(data['residual'][batch].to(args.device),
                                                                  block_rates=True)
                    predictions = model.auxiliary_head(temporal).squeeze(-1)
                    eval_batch = torch.tensor([rows[i]['split'] == 'development_test' for i in batch.tolist()],
                                              device=args.device)
                    eval_block_sum += observed['block_nonzero'][eval_batch].sum(0)
                    eval_activity_rows += int(eval_batch.sum().item())
                else:
                    predictions = score_batch(arm, model, data, batch, args.device)
                if shuffle_order is not None:
                    residual = data['residual'][batch[:, None], shuffle_order[batch]].to(args.device)
                    if arm == 'statistics':
                        altered = model(statistic_features(residual)).squeeze(-1)
                    elif arm == 'semantic':
                        altered = predictions
                    else:
                        temporal, _ = model.temporal_features(residual)
                        altered = model.auxiliary_head(temporal).squeeze(-1)
                    if not altered.isfinite().all():
                        raise ValueError(f'nonfinite shuffled scores for {arm}')
                    shuffled_scores.update(zip(batch.tolist(), altered.tolist()))
                if not torch.isfinite(predictions).all():
                    raise ValueError(f"nonfinite scores for {arm}")
                scores.update(zip(batch.tolist(), predictions.tolist()))
            train_scores = torch.cat([score_batch(arm, model, data, batch, args.device).cpu()
                                      for batch in train.split(8)])
            if not train_scores.isfinite().all():
                raise ValueError(f"nonfinite training scores for {arm}")
        train_labels = labels[train].bool()
        train_auroc = auc(train_scores[~train_labels].tolist(), train_scores[train_labels].tolist())
        ordered = sorted(scores[i] for i in cal)
        thresholds = {str(alpha): ordered[math.ceil((1 - alpha) * len(ordered)) - 1]
                      for alpha in (.01, .05)}
        with (args.output / f"{arm}.jsonl").open("x") as handle:
            for i in scored:
                handle.write(json.dumps(dict(rows[i], logit=scores[i], threshold=thresholds["0.05"],
                                             prediction=int(scores[i] > thresholds["0.05"]),
                                             **({'shuffled_logit': shuffled_scores[i]} if shuffled_scores else {}))) + "\n")
        torch.save(model.state_dict(), args.output / f"{arm}.pt")
        receipt = dict(arm=arm, seed=args.seed, updates=updates, epochs_configured=args.epochs,
                       train_repeats_per_epoch=args.train_repeats_per_epoch,
                       batch_size=8, accumulation_steps=8, lr=args.lr, scale=args.scale,
                       atan_backward=args.atan_backward,
                       readout=args.readout, bypass_transform=args.bypass_transform,
                       block_output_scale=args.block_output_scale, block_qkv_scale=args.block_qkv_scale,
                       block_offset=args.block_offset, cache_sha256=cache_hash, thresholds=thresholds, train_n=len(train),
                       cal_n=len(cal), scored_n=len(scored), training_seconds=training_seconds,
                       train_auroc=train_auroc, loss_history=loss_history, depth=args.depth,
                       train_generator=args.train_generator, order_seed=args.order_seed,
                       block_nonzero=dict(train=(train_block_sum / train_activity_rows).cpu().tolist(),
                                          evaluation=(eval_block_sum / eval_activity_rows).cpu().tolist(),
                                          train_row_visits=train_activity_rows, evaluation_rows=eval_activity_rows)
                       if track_blocks else None)
        (args.output / f"{arm}.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
