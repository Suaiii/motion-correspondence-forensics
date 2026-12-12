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


def evaluation_matched_rates(scores, real, group, weights, alpha):
    """Descriptive ROC operating point, with a strict decision rule for ties."""
    negative = np.flatnonzero(real)
    positive = np.flatnonzero(~real)
    rates = np.empty((len(weights), scores.shape[1], scores.shape[2], 2))
    for s, a in np.ndindex(scores.shape[1:]):
        values = scores[:, s, a]
        ordered_real = negative[np.argsort(values[negative])]
        ordered_fake = positive[np.argsort(values[positive])]
        for start in range(0, len(weights), 32):
            batch = weights[start:start + 32]
            real_cumulative = batch[:, group[ordered_real]].cumsum(axis=1)
            fake_cumulative = batch[:, group[ordered_fake]].cumsum(axis=1)
            n_real = real_cumulative[:, -1]
            n_fake = fake_cumulative[:, -1]
            rank = n_real - np.floor(alpha * n_real).astype(int)
            at_cut = (real_cumulative < rank[:, None]).sum(axis=1)
            cut = values[ordered_real[at_cut]]
            real_below = np.searchsorted(values[ordered_real], cut, side="right") - 1
            fake_below = np.searchsorted(values[ordered_fake], cut, side="right")
            indices = np.arange(len(batch))
            fp = n_real - real_cumulative[indices, real_below]
            tp = n_fake - np.where(fake_below == 0, 0, fake_cumulative[indices, fake_below - 1])
            rates[start:start + len(batch), s, a] = np.column_stack((fp / n_real, tp / n_fake))
    return rates


def summarize(rates, arms, contrasts):
    effects = {}
    for a, b in contrasts:
        delta = rates[:, :, arms.index(a)] - rates[:, :, arms.index(b)]
        effects[f"{a}_minus_{b}"] = dict(
            by_seed=delta[0].tolist(), mean=delta[0].mean(axis=0).tolist(),
            paired_95_interval=np.quantile(delta[1:].mean(axis=1), [.025, .975], axis=0).T.tolist(),
        )
    return dict(by_seed=rates[0].tolist(), comparisons=effects)


def compare(root, roc_diagnostic=False, terminal_scale=False, seeds=SEEDS, rectangular=False, qkv_scale=False, block_offset=False, matched_run=None):
    arms = dict(ARMS)
    contrasts = CONTRASTS
    if terminal_scale:
        arms.update(continuous_terminal=("n3_output_scale_v1", "i1d0"),
                    discrete_terminal=("n3_output_scale_v1", "i1d1"))
        contrasts += (
            ("continuous_terminal", "continuous"),
            ("discrete_terminal", "atan"),
            ("discrete_terminal", "continuous_terminal"),
            ("discrete_terminal", "scaled"),
            ("discrete_terminal", "statistics"),
        )
    if rectangular:
        arms["rectangular"] = ("n3_rectangular_306_v1", "rectangular")
        contrasts += tuple(("rectangular", arm) for arm in ("atan", "continuous", "statistics"))
    if qkv_scale:
        arms.update(continuous_qkv=("n3_qkv_scale_v1", "i1d0"),
                    discrete_qkv=("n3_qkv_scale_v1", "i1d1"))
        contrasts += (("continuous_qkv", "continuous"),)
        contrasts += tuple(("discrete_qkv", arm)
                           for arm in ("atan", "continuous_qkv", "scaled", "statistics"))
    if block_offset:
        arms.update(continuous_offset=("n3_block_offset_v1", "i1d0"),
                    discrete_offset=("n3_block_offset_v1", "i1d1"))
        contrasts += (("continuous_offset", "continuous"),)
        contrasts += tuple(("discrete_offset", arm)
                           for arm in ("atan", "continuous_offset", "scaled", "statistics"))
    if matched_run is not None:
        arms = {arm: (matched_run, arm) for arm in ("continuous", "atan", "scaled", "statistics")}
        contrasts = tuple((a, b) for a, b in CONTRASTS if a in arms and b in arms)
    arm_names = tuple(arms)
    reference = None
    runs, hashes = [], {}
    for seed in seeds:
        scores = []
        for name, (folder, arm) in arms.items():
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
        rates = (weights @ counts.reshape(n, -1)).reshape(-1, len(seeds), len(arms), 2)
        rates /= denominators[:, None, None, :]
        result = dict(thresholds=cutoff.tolist(), **summarize(rates, arm_names, contrasts))
        if roc_diagnostic:
            result["evaluation_matched_roc_diagnostic"] = summarize(
                evaluation_matched_rates(scores[test], real, group, weights, alpha),
                arm_names, contrasts,
            )
        results[str(alpha)] = result
    return dict(seeds=seeds, arms=list(arms), metrics=["fpr", "recall"], results=results,
                calibration_real_n=int(cal.sum()), evaluation_ancestors=n,
                evaluation_real_n=int(real.sum()), evaluation_fake_n=int(fake.sum()),
                bootstrap_seed=68917, bootstrap_draws=len(draws), predictions_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--roc-diagnostic", action="store_true",
                        help="also describe ranking under equal evaluation-set false-positive limits")
    parser.add_argument("--terminal-scale", action="store_true",
                        help="include the terminal-only scaling runs and matched contrasts")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--rectangular", action="store_true", help="include the matched rectangular surrogate")
    parser.add_argument("--qkv-scale", action="store_true", help="include matched Q/K/V-only runs")
    parser.add_argument("--block-offset", action="store_true", help="include the block offset runs")
    parser.add_argument("--matched-run", type=Path,
                        help="use the four base arms from a single matched run directory")
    args = parser.parse_args()
    if args.matched_run is not None and any((args.terminal_scale, args.rectangular,
                                             args.qkv_scale, args.block_offset)):
        parser.error("--matched-run is only for the four base arms")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    print(json.dumps(compare(args.runs, args.roc_diagnostic, args.terminal_scale, args.seeds, args.rectangular, args.qkv_scale, args.block_offset, args.matched_run),
                     indent=2, allow_nan=False))
