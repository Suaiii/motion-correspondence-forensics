"""Pair four-arm effects across readouts and residual-transform interventions."""

import argparse
import json
from pathlib import Path

import numpy as np

from attribute_native_pairs import CONTRAST
from compare_experts import read_scores
from paired_head_auc import auc_plan, weighted_auc
from run import digest


TRIALS = ("ema", "positions", "unordered", "unordered_scaled", "unordered_bypass")
ARMS = ("i0d0", "i0d1", "i1d0", "i1d1")
COMPARISONS = {
    "ema_increment": ("ema", "positions"),
    "position_increment": ("positions", "unordered"),
    "scale_increment": ("unordered_scaled", "unordered"),
    "transform_increment": ("unordered", "unordered_bypass"),
}


def summarize(trials, output, draws, *, trial_names=TRIALS, comparisons=COMPARISONS):
    reference = None
    plans, hashes = {}, {}
    for trial in trial_names:
        plans[trial] = []
        for arm in ARMS:
            path = trials / trial / f"{arm}.jsonl"
            keys, scores = read_scores(path)
            if reference is None:
                reference = keys
                evaluation = np.array([row[2] == "development_test" for row in keys])
                rows = [row for row in keys if row[2] == "development_test"]
                _, ancestors = np.unique([row[1] for row in rows], return_inverse=True)
                fake = np.array([row[3] for row in rows], dtype=bool)
                source = np.array([row[4] or "" for row in rows])
                groups = sorted(set(source[fake]))
                masks = [~fake | (source == group) for group in groups]
            if keys != reference:
                raise ValueError("predictions do not have the same samples and identity order")
            plans[trial].append([auc_plan(scores[evaluation][mask], fake[mask], ancestors[mask])
                                 for mask in masks])
            hashes[f"{trial}/{arm}"] = digest(path)
    count = int(ancestors.max()) + 1
    seed = 69017
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(count, dtype=int),
                         rng.multinomial(count, np.full(count, 1 / count), size=draws)])
    values = {}
    for trial, plan in plans.items():
        cells = np.column_stack([
            np.mean([weighted_auc(group, weights) for group in arm], axis=0)
            for arm in plan
        ])
        values[trial] = np.column_stack([cells, cells @ CONTRAST.T])
    valid = np.isfinite(np.stack(list(values.values()), axis=0)).all(axis=(0, 2))
    if not valid[0] or valid.sum() < .9 * draws:
        raise ValueError("too many draws lost a class or source")
    valid[0] = False
    comparisons = {name: values[a] - values[b] for name, (a, b) in comparisons.items()}
    metrics = {
        name: dict(point=sample[0].tolist(),
                   paired_95_interval=np.quantile(sample[valid], [.025, .975], axis=0).tolist())
        for name, sample in (values | comparisons).items()
    }
    result = dict(fields=(*ARMS, "integration", "discretization", "interaction"),
                  bootstrap_seed=seed, bootstrap_draws=int(valid.sum()), eval_ancestors=count,
                  eval_rows=int(evaluation.sum()), generators=groups, minimum_meaningful_macro_auc=.01,
                  predictions_sha256=hashes, metrics=metrics)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    summarize(args.trials, args.output, args.bootstrap)


if __name__ == "__main__":
    main()
