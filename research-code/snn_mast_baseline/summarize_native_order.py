"""Read saved native four-arm predictions and measure paired order contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from attribute_native_pairs import CONTRAST
from paired_head_auc import auc_plan, weighted_auc
from run import digest


def summarize(cache, run, draws):
    metrics = json.loads((run / "metrics.json").read_text())
    predictions = run / "scores.pt"
    if digest(cache) != metrics["cache_sha256"]["dense"]:
        raise ValueError("dense cache differs from the training receipt")
    rows = torch.load(cache, weights_only=True, map_location="cpu")["rows"]
    evaluation = [row for row in rows if row["split"] == "development_test"]
    fake = np.array([row["label"] == 1 for row in evaluation])
    source = np.array([row["generator"] or "" for row in evaluation])
    masks = [~fake | (source == name) for name in metrics["sources"]]
    ancestors, membership = np.unique([row["ancestor_id"] for row in evaluation], return_inverse=True)
    count = len(ancestors)
    if count != metrics["evaluation_ancestors"] or len(evaluation) != metrics["evaluation_n"]:
        raise ValueError("evaluation denominator differs from the training receipt")
    scores = torch.load(predictions, weights_only=True, map_location="cpu")
    seed = 6817
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(count, dtype=int),
                         rng.multinomial(count, np.full(count, 1 / count), size=draws)])

    def aucs(cadence, train_permuted, test_permuted):
        runs = []
        for seed in metrics["seeds"]:
            cells = []
            for arm in range(4):
                key = (seed, cadence, train_permuted, arm, cadence, test_permuted)
                values = scores[str(key)].numpy()
                if values.shape != fake.shape or not np.isfinite(values).all():
                    raise ValueError(f"invalid prediction vector for {key}")
                plans = [auc_plan(values[m], fake[m], membership[m]) for m in masks]
                cells.append(np.mean([weighted_auc(plan, weights) for plan in plans], axis=0))
            cells = np.column_stack(cells)
            runs.append(np.column_stack((cells, cells @ CONTRAST.T)))
        return np.stack(runs, axis=1)

    def describe(values):
        valid = np.isfinite(values[1:]).all(axis=(1, 2))
        if not np.isfinite(values[0]).all() or valid.sum() < .9 * draws:
            raise ValueError("too many ancestor draws omitted a source or class")
        return dict(by_seed=values[0].tolist(), mean=values[0].mean(axis=0).tolist(),
                    paired_95_interval=np.quantile(values[1:][valid].mean(axis=1),
                                                   [.025, .975], axis=0).tolist(),
                    accepted_bootstrap_draws=int(valid.sum()))

    results = {}
    for cadence in ("dense", "sparse"):
        ordered = aucs(cadence, False, False)
        shuffled = aucs(cadence, False, True)
        retrained = aucs(cadence, True, True)
        results[cadence] = dict(ordered=describe(ordered),
                                test_order_effect=describe(ordered - shuffled),
                                matched_order_effect=describe(ordered - retrained))
    return dict(seeds=metrics["seeds"], fields=metrics["fields"], bootstrap_seed=seed,
                evaluation_ancestors=count, source_scores_sha256=digest(predictions), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_cache", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    result = summarize(args.dense_cache, args.run, args.bootstrap)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
