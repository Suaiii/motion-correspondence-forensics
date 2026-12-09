"""Compare independent N3 heads at thresholds frozen on clean real calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_experts import read_scores
from run import digest


SEEDS = (17, 29, 43)
ARMS = {
    "continuous": ("independent_306_v1", "continuous"),
    "atan": ("independent_306_v1", "atan"),
    "scaled": ("independent_306_v1", "scaled"),
    "statistics": ("independent_306_v1", "statistics"),
    "continuous_mean": ("n3_token_mean_v1", "i1d0"),
    "discrete_mean": ("n3_token_mean_v1", "i1d1"),
}
CONTRASTS = (
    ("discrete_mean", "continuous_mean"),
    ("discrete_mean", "statistics"),
    ("scaled", "continuous"),
    ("scaled", "atan"),
    ("scaled", "statistics"),
)


def compare(root):
    reference = None
    runs, hashes = [], {}
    for seed in SEEDS:
        scores = []
        for name, (folder, arm) in ARMS.items():
            path = root / folder / f"seed{seed}" / f"{arm}.jsonl"
            keys, values = read_scores(path)
            if reference is None:
                reference = keys
            if keys != reference:
                raise ValueError(f"score rows differ at {path}")
            scores.append(values)
            hashes[f"{seed}/{name}"] = digest(path)
        runs.append(scores)
    _, ancestors, split, labels, _, _ = map(np.asarray, zip(*reference))
    cal = split == "calibration"
    test = split == "development_test"
    if not np.all(labels[cal] == 0) or len(set(ancestors[cal])) != cal.sum():
        raise ValueError("calibration requires distinct real ancestors")
    if set(labels[test]) != {0, 1} or cal.sum() < 100:
        raise ValueError("missing classes or insufficient real calibration")
    _, group = np.unique(ancestors[test], return_inverse=True)
    n = int(group.max()) + 1

    def group_sum(rows):
        output = np.zeros((n, *rows.shape[1:]))
        np.add.at(output, group, rows)
        return output

    scores = np.asarray(runs).transpose(2, 0, 1)
    real = labels[test] == 0
    fake = ~real
    classes = np.column_stack((real, fake))
    rng = np.random.default_rng(68917)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=1000)
    weights = np.vstack((np.ones(n, dtype=int), draws))
    denominators = weights @ group_sum(classes)
    if not np.all(denominators > 0):
        raise ValueError("a resample omitted an evaluation class")

    results = {}
    for alpha in (.01, .05):
        cutoff = np.sort(scores[cal], axis=0)[int(np.ceil((1 - alpha) * cal.sum())) - 1]
        decisions = scores[test] > cutoff
        counts = group_sum(decisions[..., None] & classes[:, None, None, :])
        rates = (weights @ counts.reshape(n, -1)).reshape(-1, len(SEEDS), len(ARMS), 2)
        rates /= denominators[:, None, None, :]
        effects = {}
        for a, b in CONTRASTS:
            delta = rates[:, :, tuple(ARMS).index(a)] - rates[:, :, tuple(ARMS).index(b)]
            effects[f"{a}_minus_{b}"] = dict(
                by_seed=delta[0].tolist(), mean=delta[0].mean(axis=0).tolist(),
                paired_95_interval=np.quantile(delta[1:].mean(axis=1), [.025, .975], axis=0).T.tolist(),
            )
        results[str(alpha)] = dict(thresholds=cutoff.tolist(), by_seed=rates[0].tolist(),
                                   comparisons=effects)
    return dict(seeds=SEEDS, arms=list(ARMS), metrics=["fpr", "recall"], results=results,
                calibration_real_n=int(cal.sum()), evaluation_ancestors=n,
                evaluation_real_n=int(real.sum()), evaluation_fake_n=int(fake.sum()),
                bootstrap_seed=68917, bootstrap_draws=len(draws), predictions_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.runs), indent=2, allow_nan=False))
