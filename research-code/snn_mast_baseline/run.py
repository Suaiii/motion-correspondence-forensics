"""Build an X-CLIP feature cache, then train and score matched baselines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
import json
import math
from pathlib import Path

import torch

from features import MODEL_ID, decode, encode, load_backbone
from model import Detector, objective

ARMS = ("i0d0", "i0d1", "i1d0", "i1d1", "ann_reference")
SPLITS = {"train", "calibration", "development_test"}
FEATURES = ("residual", "video", "trajectory")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit_rows(rows, *, evaluation_only=False):
    seen_keys, assignments = set(), {}
    for row in rows:
        ancestor = row["ancestor_id"]
        split = row["split"]
        if not isinstance(ancestor, str) or not ancestor.strip() or split not in SPLITS:
            raise ValueError("invalid ancestor or development split")
        if not row["sample_id"] or not row["condition"] or row["label"] not in (0, 1):
            raise ValueError("invalid sample ID, condition, or binary label")
        if assignments.setdefault(ancestor, split) != split:
            raise ValueError(f"ancestor crosses splits: {ancestor}")
        key = row["sample_id"], row["condition"]
        if key in seen_keys:
            raise ValueError(f"duplicate sample and condition: {key}")
        seen_keys.add(key)
    expected = SPLITS - {"train"} if evaluation_only else SPLITS
    if set(assignments.values()) != expected:
        raise ValueError(f"expected splits: {sorted(expected)}")


def decode_row(row):
    row["video_sha256"] = digest(Path(row["path"]))
    if row.get("expected_sha256", row["video_sha256"]) != row["video_sha256"]:
        raise ValueError(f"video checksum mismatch: {row['sample_id']}")
    policy = row.get("sampling_policy", "nearest_unique")
    if policy not in {"nearest_unique", "nearest_repeat", "matched_3fps"}:
        raise ValueError(f"unknown sampling policy: {policy}")
    pixels, timestamps = decode(row["path"], allow_repeat=policy == "nearest_repeat",
                                match_three_fps=policy == "matched_3fps")
    row["repeated_frames"] = len(timestamps) - len(set(timestamps))
    row["pts_seconds"] = timestamps
    return pixels


def cache(args):
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    audit_rows(rows)
    for row in rows:
        media_path = Path(row["path"]).resolve(strict=True)
        if "final_sealed" in media_path.parts:
            raise ValueError("sealed final input")
        row["path"] = str(media_path)
    if args.output.exists():
        raise FileExistsError(args.output)
    backbone = load_backbone(args.checkpoint, args.device)
    checkpoint = Path(args.checkpoint) / "model.safetensors"
    source = dict(checkpoint=args.checkpoint, revision=args.revision,
                  weight_sha256=digest(checkpoint) if checkpoint.is_file() else None)
    features = {key: [] for key in FEATURES}
    with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
        for start in range(0, len(rows), args.cache_batch_size * 8):
            chunk = rows[start:start + args.cache_batch_size * 8]
            decoded = pool.map(decode_row, chunk)
            for offset in range(0, len(chunk), args.cache_batch_size):
                pixels = torch.stack(list(islice(decoded, args.cache_batch_size))).to(args.device)
                output = encode(backbone, pixels)
                for key in FEATURES:
                    features[key].append(output[key].cpu())
                index = start + offset + len(pixels)
                if index // 250 != (index - len(pixels)) // 250 or index == len(rows):
                    print(f"cache {index}/{len(rows)}", flush=True)
    block = {key: torch.cat(chunks) for key, chunks in features.items()}
    with args.output.open("xb") as handle:
        torch.save(dict(**block, rows=rows, source=source), handle)


def train(args):
    if args.epochs < 1 or args.batch_size < 2 or args.accumulation_steps < 1 or not 0 < args.alpha < 1:
        raise ValueError("invalid epochs, batch size or calibration alpha")
    args.output.mkdir(parents=True, exist_ok=False)
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    rows = data["rows"]
    audit_rows(rows)
    for key in FEATURES:
        if len(data[key]) != len(rows) or not torch.isfinite(data[key]).all():
            raise ValueError(f"invalid cached feature: {key}")
    train_ids = [i for i, row in enumerate(rows)
                 if row["split"] == "train" and row["condition"] in args.train_conditions]
    cal_ids = [i for i, row in enumerate(rows)
               if row["split"] == "calibration" and row["label"] == 0
               and row["condition"] == args.clean]
    if {rows[i]["label"] for i in train_ids} != {0, 1} or not cal_ids:
        raise ValueError("two training labels and clean calibration reals required")
    if len({rows[i]["ancestor_id"] for i in cal_ids}) != len(cal_ids):
        raise ValueError("use exactly one clean real calibration score per ancestor")
    y = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    ids = torch.tensor(train_ids)
    for arm in args.arms:
        torch.manual_seed(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        model = Detector(integrate=arm.startswith("i1"), discrete=arm.endswith("d1"),
                         video_dim=data["video"].shape[-1], dense_reference=arm == "ann_reference")
        model.to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        updates = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = ids[torch.randperm(len(ids), generator=generator)]
            for group in order.split(args.batch_size * args.accumulation_steps):
                optimizer.zero_grad(set_to_none=True)
                for batch in group.split(args.batch_size):
                    features = [data[k][batch].to(args.device) for k in FEATURES]
                    loss = objective(model(*features), y[batch].to(args.device))
                    if not torch.isfinite(loss):
                        raise ValueError(f"nonfinite training loss in {arm}")
                    (loss * (len(batch) / len(group))).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                if updates == 1 or updates % 100 == 0:
                    print(f"{arm} epoch {epoch}/{args.epochs}, update {updates}, loss {loss.item():.5f}", flush=True)
            scheduler.step()
            print(f"{arm} epoch {epoch}/{args.epochs}, {updates} optimizer updates", flush=True)
        model.eval()
        scores, rates, layer_rates, layers = [], [], [], []
        with torch.inference_mode():
            for batch in torch.arange(len(rows)).split(args.batch_size):
                result = model(*(data[k][batch].to(args.device) for k in FEATURES), diagnostics=True)
                scores.extend(result["logit"].tolist())
                rates.extend(result["input_rate"].tolist())
                layer_rates.extend(result["layer_activity"].tolist())
                layers.extend(result["layer_rms"].tolist())
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"nonfinite logits in {arm}")
        cut = max(0, math.ceil((1 - args.alpha) * len(cal_ids)) - 1)
        threshold = sorted(scores[i] for i in cal_ids)[cut]
        with (args.output / f"{arm}.jsonl").open("x") as handle:
            for row, score, rate, layer_rate, layer in zip(rows, scores, rates, layer_rates, layers):
                handle.write(json.dumps(dict(**row, logit=score, threshold=threshold,
                                             prediction=int(score > threshold),
                                             input_rate=rate, layer_activity=layer_rate,
                                             layer_rms=layer)) + "\n")
        torch.save(model.state_dict(), args.output / f"{arm}.pt")
        receipt = dict(seed=args.seed, updates=updates, epochs=args.epochs, lr=args.lr,
                       accumulation_steps=args.accumulation_steps,
                       batch_size=args.batch_size, train_conditions=args.train_conditions,
                       alpha=args.alpha, clean=args.clean, calibration_n=len(cal_ids),
                       threshold=threshold, parameters=sum(p.numel() for p in model.parameters()),
                       cache_sha256=digest(args.cache))
        (args.output / f"{arm}.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    from features import REVISION

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("cache")
    build.add_argument("manifest", type=Path)
    build.add_argument("output", type=Path)
    build.add_argument("--checkpoint", default=MODEL_ID)
    build.add_argument("--decode-workers", type=int, default=1)
    build.add_argument("--cache-batch-size", type=int, default=1)
    build.set_defaults(revision=REVISION)
    fit = sub.add_parser("train")
    fit.add_argument("cache", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:-1])
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--seed", type=int, default=2025)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--accumulation-steps", type=int, default=1)
    fit.add_argument("--lr", type=float, default=1e-5)
    fit.add_argument("--alpha", type=float, default=0.1)
    fit.add_argument("--clean", default="original")
    fit.add_argument("--train-conditions", nargs="+", default=["original"])
    for command in (build, fit):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    (cache if args.action == "cache" else train)(args)


if __name__ == "__main__":
    main()
