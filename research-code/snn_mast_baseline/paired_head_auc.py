"""Estimate same-ancestor AUROC differences for independent head runs."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from attribute_native_pairs import CONTRAST
from compare_experts import read_scores
from run import digest


def auc_plan(scores, is_fake, ancestors):
    sort = np.argsort(scores, kind="stable")
    ranked = scores[sort]
    starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    return ancestors[sort], is_fake[sort], starts


def weighted_auc(plan, weights):
    ancestors, fake, starts = plan
    sample_weights = weights[:, ancestors]
    negative = np.add.reduceat(sample_weights * ~fake, starts, axis=1)
    positive = np.add.reduceat(sample_weights * fake, starts, axis=1)
    credit = (negative.cumsum(axis=1) - .5 * negative) * positive
    denominator = negative.sum(axis=1) * positive.sum(axis=1)
    return np.divide(credit.sum(axis=1), denominator,
                     out=np.full(len(weights), np.nan), where=denominator > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--archived-factorial", action="store_true",
                        help="pair the original joint N3 four arms, including training rows in audit")
    parser.add_argument("--terminal-scale", type=Path,
                        help="also pair terminal-scaling runs from this directory")
    parser.add_argument("--rectangular", type=Path, help="include the matched rectangular surrogate")
    parser.add_argument("--qkv-scale", type=Path, help="include matched Q/K/V-only runs")
    parser.add_argument("--block-offset", type=Path, help="include the block offset runs")
    args = parser.parse_args()
    if any((args.terminal_scale, args.rectangular, args.qkv_scale, args.block_offset)) and args.archived_factorial:
        parser.error("optional surrogate and scale comparisons require independent heads")
    if args.bootstrap < 1:
        parser.error("bootstrap must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    arms = (("i0d0", "i0d1", "i1d0", "i1d1") if args.archived_factorial
            else ("continuous", "atan", "scaled", "statistics"))
    terminal_arms = {"continuous_terminal": "i1d0", "discrete_terminal": "i1d1"}
    if args.terminal_scale is not None:
        arms += tuple(terminal_arms)
    if args.rectangular is not None:
        arms += ("rectangular",)
    qkv_arms = {"continuous_qkv": "i1d0", "discrete_qkv": "i1d1"}
    if args.qkv_scale is not None:
        arms += tuple(qkv_arms)
    offset_arms = {"continuous_offset": "i1d0", "discrete_offset": "i1d1"}
    if args.block_offset is not None:
        arms += tuple(offset_arms)
    common_keys = None
    plans = {}
    hashes = {}
    for seed in args.seeds:
        for arm in arms:
            if arm in terminal_arms:
                path = args.terminal_scale / f"seed{seed}/{terminal_arms[arm]}.jsonl"
            elif arm in qkv_arms:
                path = args.qkv_scale / f"seed{seed}/{qkv_arms[arm]}.jsonl"
            elif arm in offset_arms:
                path = args.block_offset / f"seed{seed}/{offset_arms[arm]}.jsonl"
            elif arm == "rectangular":
                path = args.rectangular / f"seed{seed}/rectangular.jsonl"
            else:
                path = args.root / f"seed{seed}/{arm}.jsonl"
            keys, scores = read_scores(path, has_training=args.archived_factorial)
            if common_keys is None:
                common_keys = keys
                evaluation = np.array([k[2] == "development_test" for k in keys])
                rows = [k for k in keys if k[2] == "development_test"]
                _, ancestors = np.unique([r[1] for r in rows], return_inverse=True)
                labels = np.array([r[3] for r in rows], dtype=bool)
                generators = np.array([r[4] or "" for r in rows])
                groups = sorted(set(generators[labels]))
                masks = [(~labels) | (generators == g) for g in groups]
            elif keys != common_keys:
                raise ValueError("score rows differ across runs")
            plans[seed, arm] = [auc_plan(scores[evaluation][mask], labels[mask], ancestors[mask])
                                for mask in masks]
            hashes[f"{seed}/{arm}"] = digest(path)
    n_anc = int(ancestors.max()) + 1
    rng = np.random.default_rng(40617)
    probability = np.full(n_anc, 1 / n_anc)
    point = np.empty((len(args.seeds), len(arms), len(groups)))
    batches = []
    for start in range(0, args.bootstrap + 1, 16):
        size = min(16, args.bootstrap + 1 - start)
        weights = rng.multinomial(n_anc, probability, size=size)
        if start == 0:
            weights[0] = 1
        values = np.empty((size, *point.shape))
        for i, seed in enumerate(args.seeds):
            for j, arm in enumerate(arms):
                values[:, i, j] = np.column_stack([weighted_auc(plan, weights)
                                                    for plan in plans[seed, arm]])
        if start == 0:
            point[:] = values[0]
            values = values[1:]
        batches.append(values)
    bootstrap = np.concatenate(batches)
    bootstrap = bootstrap[np.isfinite(bootstrap).all(axis=(1, 2, 3))]
    if len(bootstrap) < 0.9 * args.bootstrap:
        raise ValueError("too many ancestor draws omit a generator or class")
    if args.archived_factorial:
        names = ("integration", "discretization", "interaction")
        contrasts = CONTRAST
    else:
        names = ("scaled_minus_continuous", "scaled_minus_atan", "scaled_minus_statistics")
        pairs = [(2, 0), (2, 1), (2, 3)]
        if args.terminal_scale is not None:
            names += ("continuous_terminal_minus_continuous", "discrete_terminal_minus_atan",
                      "discrete_terminal_minus_continuous_terminal", "discrete_terminal_minus_scaled",
                      "discrete_terminal_minus_statistics")
            pairs += [(4, 0), (5, 1), (5, 4), (5, 2), (5, 3)]
        if args.rectangular is not None:
            references = ("atan", "continuous", "statistics")
            names += tuple(f"rectangular_minus_{arm}" for arm in references)
            pairs += [(arms.index("rectangular"), arms.index(arm)) for arm in references]
        if args.qkv_scale is not None:
            qkv_pairs = [("continuous_qkv", "continuous")]
            qkv_pairs += [("discrete_qkv", arm)
                          for arm in ("atan", "continuous_qkv", "scaled", "statistics")]
            names += tuple(f"{a}_minus_{b}" for a, b in qkv_pairs)
            pairs += [(arms.index(a), arms.index(b)) for a, b in qkv_pairs]
        if args.block_offset is not None:
            offset_pairs = [("continuous_offset", "continuous")]
            offset_pairs += [("discrete_offset", arm)
                             for arm in ("atan", "continuous_offset", "scaled", "statistics")]
            names += tuple(f"{a}_minus_{b}" for a, b in offset_pairs)
            pairs += [(arms.index(a), arms.index(b)) for a, b in offset_pairs]
        basis = np.eye(len(arms))
        contrasts = [basis[a] - basis[b] for a, b in pairs]
    macro = point.mean(axis=-1)
    worst = point.min(axis=-1)
    macro_boot = bootstrap.mean(axis=-1)
    worst_boot = bootstrap.min(axis=-1)
    comparisons, worst_comparisons, source_comparisons = {}, {}, {}
    for name, contrast in zip(names, contrasts):
        delta = macro @ contrast
        sampled = macro_boot @ contrast
        comparisons[name] = dict(
            by_seed=delta.tolist(), mean=float(delta.mean()),
            paired_95_interval=np.quantile(sampled.mean(axis=1), [.025, .975]).tolist(),
            between_seed_differences=[
                dict(seed_a=args.seeds[a], seed_b=args.seeds[b],
                     difference_a_minus_b=float(delta[a] - delta[b]),
                     paired_95_interval=np.quantile(sampled[:, a] - sampled[:, b], [.025, .975]).tolist())
                for a, b in combinations(range(len(args.seeds)), 2)
            ],
        )
        worst_delta = worst @ contrast
        worst_sampled = (worst_boot @ contrast).mean(axis=1)
        worst_comparisons[name] = dict(
            by_seed=worst_delta.tolist(), mean=float(worst_delta.mean()),
            paired_95_interval=np.quantile(worst_sampled, [.025, .975]).tolist(),
        )
        source_delta = np.einsum("sag,a->sg", point, contrast)
        source_sampled = np.einsum("bsag,a->bg", bootstrap, contrast) / len(args.seeds)
        source_intervals = np.quantile(source_sampled, [.025, .975], axis=0).T
        source_comparisons[name] = {
            group: dict(by_seed=delta.tolist(), mean=float(delta.mean()),
                        paired_95_interval=interval.tolist())
            for group, delta, interval in zip(groups, source_delta.T, source_intervals)
        }
    output = dict(axes=arms, seeds=args.seeds, evaluation_ancestors=n_anc, by_seed_auc=macro.tolist(),
                  generators=groups, by_seed_generator_auc=point.tolist(),
                  by_seed_worst_auc=worst.tolist(), worst_comparisons=worst_comparisons,
                  source_comparisons=source_comparisons,
                  bootstrap_seed=40617, bootstrap_draws=len(bootstrap), comparisons=comparisons,
                  bootstrap_scope="evaluation ancestors conditional on the listed training seeds",
                  predictions_sha256=hashes)
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
