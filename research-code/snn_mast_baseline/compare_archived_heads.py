"""Compare joint and auxiliary discrimination in archived integrated arms."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_head_auc import auc_plan, weighted_auc
from run import digest


def compare(root, draws=1000, seed=40617):
    arms = ("i1d0", "i1d1")
    heads = ("logit", "auxiliary")
    identity_fields = ("sample_id", "ancestor_id", "label", "generator", "condition", "expected_sha256")
    metadata = None
    plans, hashes = [], {}
    for arm in arms:
        path = root / f"{arm}.jsonl"
        with path.open() as handle:
            rows = [r for line in handle if (r := json.loads(line))["split"] == "development_test"]
        identity = [tuple(r[k] for k in identity_fields) for r in rows]
        if len({row[0] for row in identity}) != len(rows):
            raise ValueError("duplicate development clip")
        if metadata is None:
            metadata = identity
            ancestors, membership = np.unique([r[1] for r in identity], return_inverse=True)
            fake = np.array([r[2] == 1 for r in identity])
            generators = np.array([r[3] or "" for r in identity])
            groups = sorted(set(generators[fake]))
            if not (~fake).any() or not groups or "" in groups:
                raise ValueError("expected real clips and named generators")
            masks = [~fake | (generators == group) for group in groups]
        elif metadata != identity:
            raise ValueError("archive arms differ in evaluation identity or order")
        hashes[arm] = digest(path)
        for head in heads:
            scores = np.array([r[head] for r in rows])
            if not np.isfinite(scores).all():
                raise ValueError(f"nonfinite scores in {arm}/{head}")
            plans.append([auc_plan(scores[m], fake[m], membership[m]) for m in masks])

    def calculate(weights):
        return np.column_stack([np.mean([weighted_auc(p, weights) for p in plan], axis=0)
                                for plan in plans])

    n = len(ancestors)
    rng = np.random.default_rng(seed)
    probability = np.full(n, 1 / n)
    point = calculate(np.ones((1, n), dtype=int))[0]
    bootstrap = np.concatenate([
        calculate(rng.multinomial(n, probability, size=min(16, draws - start)))
        for start in range(0, draws, 16)
    ])
    bootstrap = bootstrap[np.isfinite(bootstrap).all(axis=1)]
    if not np.isfinite(point).all() or len(bootstrap) < .9 * draws:
        raise ValueError("too many resamples omitted a class or source")
    contrasts = {
        "joint_discrete_minus_continuous": [-1, 0, 1, 0],
        "auxiliary_discrete_minus_continuous": [0, -1, 0, 1],
        "change_in_discrete_effect_joint_minus_auxiliary": [-1, 1, 1, -1],
    }
    return dict(axes=[f"{arm}/{head}" for arm in arms for head in heads],
                by_head_macro_auc=point.tolist(), evaluation_clips=len(fake),
                evaluation_ancestors=n, bootstrap_seed=seed, bootstrap_draws=len(bootstrap),
                predictions_sha256=hashes,
                comparisons={k: dict(estimate=float(point @ v),
                                     paired_95_interval=np.quantile(bootstrap @ v, [.025, .975]).tolist())
                             for k, v in contrasts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.scores), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
