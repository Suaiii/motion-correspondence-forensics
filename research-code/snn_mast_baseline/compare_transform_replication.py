"""Pair the N3 transform or readout comparisons on common evaluation ancestors."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_experts import read_scores
from paired_head_auc import auc_plan, weighted_auc
from run import digest


SEEDS = (17, 29, 43)
CELLS = (("original", "i1d0"), ("bypass", "i1d0"),
         ("original", "i1d1"), ("bypass", "i1d1"))
CONTRASTS = {
    "continuous_bypass_minus_original": [-1, 1, 0, 0],
    "discrete_bypass_minus_original": [0, 0, -1, 1],
    "discrete_minus_continuous_bypass_effect": [1, -1, -1, 1],
}


def compare(root, token_mean=None):
    cells_to_compare = CELLS
    contrasts = CONTRASTS
    if token_mean is not None:
        cells_to_compare = tuple(("token_mean" if mode == "bypass" else "original", arm)
                                 for mode, arm in CELLS)
        contrasts = {name.replace("bypass", "token_mean"): vector
                     for name, vector in CONTRASTS.items()}
    reference = None
    runs, evidence = [], {}
    cache_hash = None
    for seed in SEEDS:
        cells = []
        for mode, arm in cells_to_compare:
            folder = token_mean / f"seed{seed}" if mode == "token_mean" else root / f"seed{seed}_{mode}"
            path = folder / f"{arm}.jsonl"
            receipt = json.loads(path.with_suffix(".json").read_text())
            expected = dict(seed=seed, arm=arm, updates=306, epochs_configured=10,
                            batch_size=8, accumulation_steps=8, lr=1e-4, scale=1.0,
                            readout="token_mean" if mode == "token_mean" else "unordered",
                            bypass_transform=mode == "bypass",
                            train_n=19560, cal_n=1000, scored_n=18484)
            if any(receipt[key] != value for key, value in expected.items()):
                raise ValueError(f"incompatible training receipt for {path}")
            if cache_hash is None:
                cache_hash = receipt["cache_sha256"]
            if cache_hash != receipt["cache_sha256"]:
                raise ValueError("different training caches")
            keys, scores = read_scores(path)
            if reference is None:
                reference = keys
                heldout = np.array([r[2] == "development_test" for r in keys])
                rows = [r for r, keep in zip(keys, heldout) if keep]
                ancestors, membership = np.unique([r[1] for r in rows], return_inverse=True)
                fake = np.array([r[3] == 1 for r in rows])
                generator = np.array([r[4] or "" for r in rows])
                groups = sorted(set(generator[fake]))
                masks = [~fake | (generator == group) for group in groups]
            if keys != reference:
                raise ValueError(f"prediction identities or order differ for {path}")
            scores = scores[heldout]
            cells.append([auc_plan(scores[m], fake[m], membership[m]) for m in masks])
            evidence[f"{seed}/{mode}/{arm}"] = dict(receipt=receipt, predictions_sha256=digest(path))
        runs.append(cells)

    def calculate(weights):
        return np.stack([
            np.stack([np.stack([weighted_auc(p, weights) for p in plans], axis=-1)
                      for plans in cells], axis=1)
            for cells in runs
        ], axis=1)

    count = len(ancestors)
    point = calculate(np.ones((1, count), dtype=int))[0]
    rng = np.random.default_rng(40617)
    boot = np.concatenate([
        calculate(rng.multinomial(count, np.full(count, 1 / count), size=min(16, 1000 - i)))
        for i in range(0, 1000, 16)
    ])
    if not np.isfinite(boot).all():
        raise ValueError("a bootstrap draw omitted an evaluation class or generator")
    def paired_contrasts(observed, resampled):
        comparisons = {}
        for name, contrast in contrasts.items():
            per_seed = observed @ contrast
            samples = (resampled @ contrast).mean(axis=1)
            comparisons[name] = dict(
                by_seed=per_seed.tolist(), mean=float(per_seed.mean()),
                paired_95_interval=np.quantile(samples, [.025, .975]).tolist(),
            )
        return comparisons

    macro = point.mean(axis=-1)
    worst = point.min(axis=-1)
    comparisons = paired_contrasts(macro, boot.mean(axis=-1))
    worst_comparisons = paired_contrasts(worst, boot.min(axis=-1))
    return dict(seeds=SEEDS, cells=cells_to_compare, evaluation_ancestors=count,
                real_n=int((~fake).sum()), generated_n=int(fake.sum()), generators=groups,
                bootstrap_seed=40617, bootstrap_draws=len(boot), cache_sha256=cache_hash,
                macro_auc=macro.tolist(), worst_auc=worst.tolist(),
                comparisons=comparisons, worst_comparisons=worst_comparisons, runs=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--token-mean", type=Path, help="compare this run with the original unordered arms")
    args = parser.parse_args()
    print(json.dumps(compare(args.predictions, args.token_mean), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
