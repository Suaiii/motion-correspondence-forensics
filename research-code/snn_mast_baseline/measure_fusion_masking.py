"""Measure how a common independently trained semantic expert changes each 2x2 effect."""

import argparse
import json
from pathlib import Path

import numpy as np

from attribute_native_pairs import CONTRAST
from compare_experts import read_scores, standardized
from paired_head_auc import auc_plan, weighted_auc
from run import digest

ARMS = ("i0d0", "i0d1", "i1d0", "i1d1")
TRIALS = ("ema", "unordered", "unordered_scaled")
FIELDS = (*ARMS, "integration", "discretization", "interaction")


def measure(readouts, semantic_path, draws, seed):
    keys, semantic = read_scores(semantic_path)
    cal = np.array([k[2] == "calibration" and k[3] == 0 for k in keys])
    evaluation = np.array([k[2] == "development_test" for k in keys])
    rows = [k for k, include in zip(keys, evaluation) if include]
    _, ancestor_ids = np.unique([r[1] for r in rows], return_inverse=True)
    fake = np.array([r[3] for r in rows], dtype=bool)
    generators = np.array([r[4] or "" for r in rows])
    sources = sorted(set(generators[fake]))
    masks = [~fake | (generators == source) for source in sources]
    if not cal.any() or not masks or not (~fake).any():
        raise ValueError("expected real calibration and both evaluation classes")
    if len({k[1] for k, include in zip(keys, cal) if include}) != cal.sum():
        raise ValueError("expected one real calibration clip per ancestor")
    n = int(ancestor_ids.max()) + 1
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n, dtype=int),
                         rng.multinomial(n, np.full(n, 1 / n), size=draws)])
    calibrated_semantic = standardized(semantic, cal)

    def macro(values):
        heldout = values[evaluation]
        return np.mean([weighted_auc(auc_plan(heldout[mask], fake[mask], ancestor_ids[mask]), weights)
                        for mask in masks], axis=0)

    semantic_auc = macro(semantic)
    valid = np.isfinite(semantic_auc)
    if not valid[0] or valid[1:].sum() < .9 * draws:
        raise ValueError("too many bootstrap draws omitted a class or source")
    valid[0] = False

    def summary(x):
        return dict(estimate=x[0].tolist(),
                    paired_95_interval=np.quantile(x[valid], [.025, .975], axis=0).tolist())

    trials, hashes = {}, {}
    for trial in TRIALS:
        single, fused = [], []
        for arm in ARMS:
            path = readouts / trial / f"{arm}.jsonl"
            arm_keys, values = read_scores(path)
            if arm_keys != keys:
                raise ValueError("temporal and semantic prediction rows differ")
            single.append(macro(values))
            fused.append(macro(.5 * (standardized(values, cal) + calibrated_semantic)))
            hashes[f"{trial}/{arm}"] = digest(path)

        def with_effects(cells):
            cells = np.column_stack(cells)
            return np.column_stack((cells, cells @ CONTRAST.T))

        temporal, ensemble = with_effects(single), with_effects(fused)
        trials[trial] = dict(temporal=summary(temporal), fused=summary(ensemble),
                             fused_minus_temporal=summary(ensemble - temporal))

    return dict(fields=FIELDS, trials=trials, semantic=summary(semantic_auc),
                calibration_reals=int(cal.sum()), evaluation_ancestors=n,
                evaluation_rows=len(rows), sources=sources, bootstrap_seed=seed,
                bootstrap_draws=int(valid.sum()), semantic_sha256=digest(semantic_path),
                predictions_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readouts", type=Path)
    parser.add_argument("semantic_predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    result = measure(args.readouts, args.semantic_predictions, args.bootstrap, 69017)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
