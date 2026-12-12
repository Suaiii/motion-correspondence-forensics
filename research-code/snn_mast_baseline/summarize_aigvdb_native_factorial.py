"""Summarize matched MAST four-arm results on the native AIGVDBench holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import digest


FACTORIAL = ("i0d0", "i0d1", "i1d0", "i1d1")
OTHER_HEADS = ("statistics", "semantic")
HEADS = FACTORIAL + OTHER_HEADS + ("equal_weight_fusion",)
CONTRAST = np.array([[-.5, -.5, .5, .5], [-.5, .5, -.5, .5], [1, -1, -1, 1]])
CONTRAST_NAMES = ("integration", "discretization", "interaction")
GENERATORS = ("HunyuanVideo", "Wan2.1")


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def scores_path(root, train_density, seed, test_density, arm,
                training_directory, counterpart_directory):
    if train_density == test_density:
        return root / training_directory / train_density / f"seed{seed}" / f"{arm}.jsonl"
    return root / counterpart_directory / train_density / f"seed{seed}" / f"{arm}.jsonl"


def paired_rows(reports):
    reference = reports[0]
    keys = [(row["sample_id"], row["ancestor_id"], row["split"], row["label"],
             row.get("generator"), row.get("real_source")) for row in reference]
    for rows in reports[1:]:
        observed = [(row["sample_id"], row["ancestor_id"], row["split"], row["label"],
                     row.get("generator"), row.get("real_source")) for row in rows]
        if observed != keys:
            raise ValueError("model arms or density caches have different source rows")
    return keys


def roc_auc(real_scores, fake_scores, real_weights=None, fake_weights=None):
    comparison = ((fake_scores[None, :] > real_scores[:, None]).astype(float)
                  + .5 * (fake_scores[None, :] == real_scores[:, None]))
    weights = np.ones_like(comparison)
    if real_weights is not None:
        weights *= real_weights[:, None]
    if fake_weights is not None:
        weights *= fake_weights[None, :]
    return float((comparison * weights).sum() / weights.sum())


def bootstrap_weights(ancestors, draws, seed):
    unique, assignment = np.unique(ancestors, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=draws)
    return unique, assignment, weights


def evaluate_density_pair(rows_by_head, calibration_reference, test_ancestors,
                          draws, bootstrap_seed):
    heads = list(rows_by_head)
    reference_rows = rows_by_head[heads[0]]
    keys = paired_rows(list(rows_by_head.values()))
    labels = np.asarray([key[3] for key in keys], dtype=int)
    splits = np.asarray([key[2] for key in keys])
    generators = np.asarray([key[4] or "" for key in keys], dtype=object)
    ancestors = np.asarray([key[1] for key in keys], dtype=object)
    calibration = (splits == "calibration") & (labels == 0)
    evaluation = splits == "development_test"
    real = evaluation & (labels == 0)
    fake = evaluation & (labels == 1)
    if calibration.sum() < 100 or len(set(ancestors[calibration])) != calibration.sum():
        raise ValueError("expected source-disjoint real calibration scores")
    if len(set(ancestors[evaluation])) != test_ancestors:
        raise ValueError("unexpected evaluation source ancestor count")
    if set(generators[fake]) != set(GENERATORS):
        raise ValueError("unexpected generated-source arms")

    raw = {head: np.asarray([row["logit"] for row in rows], dtype=float)
           for head, rows in rows_by_head.items()}
    if any(not np.isfinite(score).all() for score in raw.values()):
        raise ValueError("nonfinite native holdout scores")

    calibration_keys = [(row["sample_id"], row["ancestor_id"], row["label"])
                        for row in calibration_reference]
    if len(calibration_keys) != calibration.sum():
        raise ValueError("calibration rows are not aligned to the evaluation scores")
    cal_mean = {arm: float(raw[arm][calibration].mean()) for arm in ("i1d1", "semantic")}
    cal_std = {arm: float(raw[arm][calibration].std(ddof=0)) for arm in ("i1d1", "semantic")}
    if any(value <= 0 for value in cal_std.values()):
        raise ValueError("fusion calibration score variance must be positive")
    raw["equal_weight_fusion"] = .5 * sum(
        (raw[arm] - cal_mean[arm]) / cal_std[arm] for arm in ("i1d1", "semantic"))

    auc_by_head = {}
    for head, values in raw.items():
        auc_by_head[head] = {generator: roc_auc(values[real], values[fake & (generators == generator)])
                             for generator in GENERATORS}
    macro_auc = {head: float(np.mean(list(values.values())))
                 for head, values in auc_by_head.items()}

    unique, assignment, weights = bootstrap_weights(ancestors[evaluation], draws, bootstrap_seed)
    if len(unique) != test_ancestors:
        raise ValueError("paired ancestor bootstrap universe mismatch")
    eval_real = real[evaluation]
    eval_generators = generators[evaluation]
    auc_bootstrap = {head: [] for head in HEADS}
    for head in HEADS:
        values = raw[head][evaluation]
        generator_draws = []
        for generator in GENERATORS:
            real_values = values[eval_real]
            fake_mask = (labels[evaluation] == 1) & (eval_generators == generator)
            fake_values = values[fake_mask]
            real_assignment = assignment[eval_real]
            fake_assignment = assignment[fake_mask]
            kernel = ((fake_values[None, :] > real_values[:, None]).astype(float)
                      + .5 * (fake_values[None, :] == real_values[:, None]))
            weighted = weights @ kernel
            real_weights = weights[:, real_assignment]
            fake_weights = weights[:, fake_assignment]
            numerator = (weighted * fake_weights).sum(axis=1)
            denominator = (real_weights.sum(axis=1) * fake_weights.sum(axis=1))
            generator_draws.append(numerator / denominator)
        auc_bootstrap[head] = np.mean(generator_draws, axis=0)
    auc_intervals = {head: np.quantile(values, [.025, .975]).tolist()
                     for head, values in auc_bootstrap.items()}
    factorial_boot = np.stack([auc_bootstrap[head] for head in FACTORIAL], axis=1) @ CONTRAST.T
    factorial_auc_effects = {
        name: dict(estimate=float(CONTRAST[index] @ np.array(
                           [macro_auc[head] for head in FACTORIAL])),
                   paired_95_interval=np.quantile(factorial_boot[:, index],
                                                  [.025, .975]).tolist())
        for index, name in enumerate(("integration", "discretization", "interaction"))
    }
    auc_delta_intervals = {
        name: np.quantile(auc_bootstrap[left] - auc_bootstrap[right], [.025, .975]).tolist()
        for name, (left, right) in {
            "scaled_minus_atan": ("i1d1", "i0d1"),
            "scaled_minus_statistics": ("i1d1", "statistics"),
            "fusion_minus_semantic": ("equal_weight_fusion", "semantic"),
        }.items()
    }

    working_points = {}
    density_detections = {}
    for alpha in (.01, .05):
        cuts = {head: float(np.sort(raw[head][calibration])[
                    int(np.ceil((1 - alpha) * calibration.sum())) - 1]) for head in HEADS}
        detections = np.column_stack([raw[head] > cuts[head] for head in HEADS])
        density_detections[str(alpha)] = detections
        fpr = detections[real].mean(axis=0)
        recall = detections[fake].mean(axis=0)
        false_positive_by_group = np.zeros((len(unique), len(HEADS)), dtype=float)
        true_positive_by_group = np.zeros((len(unique), len(HEADS)), dtype=float)
        real_count = np.zeros(len(unique), dtype=float)
        fake_count = np.zeros(len(unique), dtype=float)
        np.add.at(real_count, assignment, real[evaluation].astype(float))
        np.add.at(fake_count, assignment, fake[evaluation].astype(float))
        eval_detections = detections[evaluation]
        eval_real = real[evaluation]
        eval_fake = fake[evaluation]
        np.add.at(false_positive_by_group, assignment[eval_real],
                  eval_detections[eval_real].astype(float))
        np.add.at(true_positive_by_group, assignment[eval_fake],
                  eval_detections[eval_fake].astype(float))
        totals = weights @ np.column_stack((real_count, fake_count))
        fp = weights @ false_positive_by_group
        tp = weights @ true_positive_by_group
        valid = (totals[:, 0] > 0) & (totals[:, 1] > 0)
        fpr_boot = fp[valid] / totals[valid, 0, None]
        recall_boot = tp[valid] / totals[valid, 1, None]
        factorial_fpr = fpr_boot[:, :4] @ CONTRAST.T
        factorial_recall = recall_boot[:, :4] @ CONTRAST.T
        rate_delta = {
            name: dict(
                fpr_effect=float(CONTRAST[index] @ fpr[:4]),
                fpr_95=np.quantile(factorial_fpr[:, index], [.025, .975]).tolist(),
                recall_effect=float(CONTRAST[index] @ recall[:4]),
                recall_95=np.quantile(factorial_recall[:, index], [.025, .975]).tolist())
            for index, name in enumerate(("integration", "discretization", "interaction"))
        }
        for name, (left, right) in {"scaled_minus_atan": (3, 1),
                                    "fusion_minus_semantic": (6, 4)}.items():
            rate_delta[name] = dict(
                fpr_effect=float(fpr[left] - fpr[right]),
                fpr_95=np.quantile(fpr_boot[:, left] - fpr_boot[:, right], [.025, .975]).tolist(),
                recall_effect=float(recall[left] - recall[right]),
                recall_95=np.quantile(recall_boot[:, left] - recall_boot[:, right],
                                      [.025, .975]).tolist())
        working_points[str(alpha)] = dict(
            thresholds=cuts,
            calibration_fpr={head: float((raw[head][calibration] > cuts[head]).mean())
                             for head in HEADS},
            evaluation_fpr=dict(zip(HEADS, fpr.tolist())),
            evaluation_recall=dict(zip(HEADS, recall.tolist())),
            recall_by_generator={generator: {
                head: float(detections[fake & (generators == generator), index].mean())
                for index, head in enumerate(HEADS)} for generator in GENERATORS},
            ancestor_paired_intervals=dict(
                fpr_95=dict(zip(HEADS, np.quantile(fpr_boot, [.025, .975], axis=0).T.tolist())),
                recall_95=dict(zip(HEADS, np.quantile(recall_boot, [.025, .975], axis=0).T.tolist())),
                paired_deltas_95=rate_delta,
                evaluation_ancestors=len(unique), draws=draws, draws_with_both_classes=int(valid.sum())),
        )
    return dict(ancestor_count=len(unique), calibration_ancestors=int(calibration.sum()),
                macro_auc=macro_auc, auc_by_generator=auc_by_head,
                macro_auc_ancestor_paired_95=auc_intervals,
                factorial_macro_auc_effects=factorial_auc_effects,
                paired_macro_auc_deltas_95=auc_delta_intervals,
                fusion_calibration_normalization=dict(mean=cal_mean, population_std=cal_std),
                working_points=working_points), density_detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("cache_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=681817)
    parser.add_argument("--training-directory", default="training")
    parser.add_argument("--counterpart-directory", default="cross_density")
    args = parser.parse_args()
    report = dict(seeds=args.seeds, heads=list(HEADS),
                  comparison="factorial mechanism effects include MAST terminal EMA readout and output-dependent LIF reset",
                  estimand="conditional on the three matched training seeds and the 1000 source-ancestor evaluation split",
                  minimum_meaningful_macro_auc_effect=0.01,
                  bootstrap_draws=args.bootstrap, train_test_cells={})
    for train_density in ("dense", "sparse"):
        for test_density in ("dense", "sparse"):
            cell_name = f"train_{train_density}_test_{test_density}"
            reports = []
            for seed in args.seeds:
                files = [scores_path(args.run_root, train_density, seed, test_density, arm,
                                     args.training_directory, args.counterpart_directory)
                         for arm in HEADS[:-1]]
                loaded = [read_jsonl(path) for path in files]
                paired_rows(loaded)
                reference = loaded[0]
                calibration = [row for row in reference
                               if row["split"] == "calibration" and row["label"] == 0]
                source = {arm: {row["sample_id"]: row for row in rows}
                          for arm, rows in zip(HEADS[:-1], loaded)}
                # Fusion uses the same seed's matched-cache calibration statistics and
                # is applied unchanged to either evaluation density.
                cal_scaled = np.array([row["logit"] for row in source["i1d1"].values()
                                       if row["split"] == "calibration" and row["label"] == 0])
                cal_semantic = np.array([row["logit"] for row in source["semantic"].values()
                                         if row["split"] == "calibration" and row["label"] == 0])
                mean_scaled, std_scaled = float(cal_scaled.mean()), float(cal_scaled.std())
                mean_semantic, std_semantic = float(cal_semantic.mean()), float(cal_semantic.std())
                fused_rows = []
                for row in reference:
                    scaled = source["i1d1"][row["sample_id"]]["logit"]
                    semantic = source["semantic"][row["sample_id"]]["logit"]
                    fused_rows.append(dict(row, logit=.5 * ((scaled - mean_scaled) / std_scaled
                                                           + (semantic - mean_semantic) / std_semantic)))
                loaded.append(fused_rows)
                row_map = dict(zip(HEADS, loaded))
                result, _ = evaluate_density_pair(row_map, calibration, 1000, args.bootstrap,
                                                  args.bootstrap_seed + seed)
                reports.append(dict(seed=seed, **result))
            report["train_test_cells"][cell_name] = reports
    if args.output.exists():
        raise FileExistsError(args.output)
    report["cache_sha256"] = {density: digest(args.cache_root / f"{density}.pt")
                              for density in ("dense", "sparse")}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
