"""Pair changes in the full-block scale effect across the two N3 budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_experts import read_scores
from paired_head_auc import auc_plan, weighted_auc
from run import digest


def compare(short, long):
    scores, hashes = [], {}
    reference = None
    for budget, folder in ((306, short), (3060, long)):
        for arm in ("atan", "scaled"):
            path = (folder / "seed17" / f"{arm}.jsonl").resolve(strict=True)
            keys, values = read_scores(path)
            receipt = json.loads(path.with_suffix(".json").read_text())
            if (receipt["seed"], receipt["arm"], receipt["updates"]) != (17, arm, budget):
                raise ValueError(f"unexpected training receipt: {path}")
            if reference is None:
                reference, cache = keys, receipt["cache_sha256"]
            if keys != reference or receipt["cache_sha256"] != cache:
                raise ValueError(f"incompatible evaluation rows or cache: {path}")
            scores.append(values)
            hashes[f"{budget}/{arm}"] = digest(path)

    heldout = np.array([row[2] == "development_test" for row in reference])
    rows = [row for row in reference if row[2] == "development_test"]
    _, group = np.unique([row[1] for row in rows], return_inverse=True)
    fake = np.array([row[3] == 1 for row in rows])
    source = np.array([row[4] or "" for row in rows])
    masks = [~fake | (source == name) for name in sorted(set(source[fake]))]
    plans = [[auc_plan(values[heldout][mask], fake[mask], group[mask]) for mask in masks]
             for values in scores]
    n = int(group.max()) + 1
    if (n, int(fake.sum()), int((~fake).sum())) != (17484, 8484, 9000):
        raise ValueError("unexpected N3 development denominators")
    rng = np.random.default_rng(40617)

    def calculate(weights):
        return np.stack([np.column_stack([weighted_auc(plan, weights) for plan in arm])
                         for arm in plans], axis=1)

    observed = calculate(np.ones((1, n), dtype=int))
    draws = np.concatenate([
        calculate(rng.multinomial(n, np.full(n, 1 / n), size=min(16, 1000 - i)))
        for i in range(0, 1000, 16)
    ])
    if not np.isfinite(draws).all():
        raise ValueError("bootstrap draw missing a source or class")

    contrasts = {"atan_budget_effect": [-1, 0, 1, 0],
                 "scaled_budget_effect": [0, -1, 0, 1],
                 "change_in_scaled_minus_atan": [1, -1, -1, 1]}
    results = {}
    for name, reduce in (("macro_auc", np.mean), ("worst_auc", np.min)):
        point = reduce(observed, axis=-1)[0]
        boot = reduce(draws, axis=-1)
        results[name] = dict(
            by_arm=point.tolist(),
            comparisons={
                label: dict(delta=float(point @ contrast),
                            paired_95_interval=np.quantile(boot @ contrast, [.025, .975]).tolist())
                for label, contrast in contrasts.items()
            },
        )
    return dict(seed=17, axes=["306/atan", "306/scaled", "3060/atan", "3060/scaled"],
                evaluation_ancestors=n, draws=len(draws), bootstrap_seed=40617,
                predictions_sha256=hashes, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("long", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.short, args.long), indent=2, allow_nan=False))
