"""Run paired synthetic order controls and fixed N3 minibatch fitting."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from run import digest
from train_temporal import make_scoring_model, score_batch, statistic_features


def order_pairs(seed, count, *, interior_only=False):
    g = torch.Generator().manual_seed(seed)
    low = .04 + .05 * torch.rand(count, 1, 7, 4, 4, generator=g)
    high = .14 + .7 * torch.rand(count, 1, 7, 4, 4, generator=g)
    base = torch.cat((torch.zeros_like(low), low, high, low, high, low, high, low), dim=1)
    order = [0, 1, 3, 5, 2, 4, 6, 7] if interior_only else [0, 1, 3, 5, 7, 2, 4, 6]
    paired = base[:, order]
    assert torch.equal(base.sort(dim=1).values, paired.sort(dim=1).values)
    assert torch.equal(base[:, 0], paired[:, 0])
    if interior_only:
        assert torch.equal(base[:, -1], paired[:, -1])
    return torch.stack((base, paired), dim=1).flatten(0, 1)


def report(logits, labels):
    return dict(bce=F.binary_cross_entropy_with_logits(logits, labels).item(),
                accuracy=((logits > 0) == labels.bool()).float().mean().item())


def fit(arm, train, labels, test, test_labels, args, synthetic):
    torch.manual_seed(args.seed)
    integrate = not arm.startswith("stateless_")
    base_arm = arm.removeprefix("stateless_")
    if arm == "invariant":
        model = torch.nn.Sequential(torch.nn.Linear(112, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    elif synthetic and arm != "statistics":
        from model import Detector
        model = Detector(integrate, base_arm != "continuous", width=24, depth=2, heads=4,
                         channel_width=4, readout="unordered" if args.interior_order else "ema",
                         block_scale=2 if base_arm == "scaled" else 1,
                         block_surrogate="rectangular" if base_arm == "rectangular" else "atan")
    else:
        model = make_scoring_model(arm, train, 2)
    model.to(args.device)

    def predict(data, indices):
        if arm == "invariant":
            return model(data["invariant"][indices].to(args.device)).squeeze(-1)
        return score_batch(arm, model, data, indices, args.device)

    def evaluate():
        model.eval()
        with torch.inference_mode():
            train_scores = torch.cat([predict(train, i) for i in torch.arange(len(labels)).split(8)])
            test_scores = torch.cat([predict(test, i) for i in torch.arange(len(test_labels)).split(8)])
            result = dict(train=report(train_scores, labels), evaluation=report(test_scores, test_labels))
            if synthetic:
                pairs = test_scores.reshape(-1, 2)
                result["paired_margin_mean"] = (pairs[:, 1] - pairs[:, 0]).mean().item()
                result["paired_correct_fraction"] = (pairs[:, 1] > pairs[:, 0]).float().mean().item()
                if arm == "invariant" or not integrate:
                    torch.testing.assert_close(pairs[:, 1], pairs[:, 0], rtol=0, atol=1e-6)
                    result["max_absolute_pair_gap"] = (pairs[:, 1] - pairs[:, 0]).abs().max().item()
            return result

    before = evaluate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    model.train()
    for _ in range(args.steps):
        indices = torch.randperm(len(labels), generator=generator)[:8] if synthetic else torch.arange(len(labels))
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(predict(train, indices), labels[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return dict(before=before, after=evaluate())


def inputs(residual, synthetic):
    stats = statistic_features(residual)
    data = dict(residual=residual, statistics=stats, video=torch.empty(len(residual), 512))
    if synthetic:
        # Sorting each spatial statistic over time produces identical vectors for each pair.
        data["invariant"] = stats.unflatten(1, (8, 14)).sort(dim=1).values.flatten(1)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fixed-arms", nargs="+", choices=("continuous", "atan", "rectangular", "scaled", "statistics"),
                        help="select arms for the fixed training-batch control")
    parser.add_argument("--interior-order", action="store_true",
                        help="hold endpoints fixed and use permutation-invariant temporal readout")
    args = parser.parse_args()
    if args.cache is not None and args.interior_order:
        parser.error("--interior-order applies only to the synthetic order control")
    if args.cache is None and args.fixed_arms:
        parser.error("--fixed-arms requires --cache")
    if args.fixed_arms and len(set(args.fixed_arms)) != len(args.fixed_arms):
        parser.error("--fixed-arms requires distinct arms")
    torch.set_num_threads(2)
    arms = ("continuous", "atan", "rectangular", "scaled", "statistics")
    result = dict(seed=args.seed, steps=args.steps, lr=args.lr, device=args.device, arms={})
    synthetic = args.cache is None
    if synthetic:
        train, test = [inputs(order_pairs(seed, count, interior_only=args.interior_order), True)
                       for seed, count in ((args.seed, 32), (args.seed + 1, 48))]
        labels, test_labels = [torch.tensor([0., 1.], device=args.device).repeat(n) for n in (32, 48)]
        if args.interior_order:
            arms += tuple(f"stateless_{arm}" for arm in arms if arm != "statistics")
        arms += ("invariant",)
        result.update(control="equal_frame_multisets", fit_pairs=32, evaluation_pairs=48,
                      evaluation_seed=args.seed + 1, fixed_endpoints=args.interior_order,
                      readout="unordered" if args.interior_order else "ema", architecture=dict(width=24, depth=2, heads=4))
    else:
        arms = args.fixed_arms or arms
        cache = torch.load(args.cache, weights_only=True, map_location="cpu")
        order = torch.randperm(len(cache["rows"]), generator=torch.Generator().manual_seed(args.seed))
        by_label = [[int(i) for i in order if cache["rows"][i]["split"] == "train"
                     and cache["rows"][i]["label"] == label][:4] for label in (0, 1)]
        indices = [i for group in by_label for i in group]
        if len(indices) != 8:
            raise ValueError("need four examples per label")
        train = test = inputs(cache["residual"][indices], False)
        labels = test_labels = torch.tensor([0.] * 4 + [1.] * 4, device=args.device)
        result.update(control="fixed_balanced_n3_train_microbatch", positions=indices, cache_sha256=digest(args.cache))
    for arm in arms:
        result["arms"][arm] = fit(arm, train, labels, test, test_labels, args, synthetic)
        print(arm, result["arms"][arm]["after"], flush=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
