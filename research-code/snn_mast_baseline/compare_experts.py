"""Compare independently trained experts with equal-weight real-calibrated fusion."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import auc
from run import audit_rows, digest


def read_scores(path, *, has_training=False):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    audit_rows(rows, evaluation_only=not has_training)
    scores = np.array([r["logit"] for r in rows], dtype=float)
    if not np.isfinite(scores).all() or any(r["condition"] != "original" for r in rows):
        raise ValueError("expected finite clean scores")
    keys = [(r["sample_id"], r["ancestor_id"], r["split"], r["label"],
             r["generator"], r["real_source"]) for r in rows]
    return keys, scores


def standardized(values, calibration):
    reference = values[calibration]
    scale = reference.std()
    if scale == 0 or not np.isfinite(scale):
        raise ValueError("calibration scores must have finite nonzero variance")
    return (values - reference.mean()) / scale


def macro_auc(scores, real, fake_groups):
    return float(np.mean([auc(scores[real].tolist(), scores[group].tolist())
                          for group in fake_groups]))


def compare(temporal_path, semantic_path, draws, seed):
    keys, temporal = read_scores(temporal_path)
    semantic_keys, semantic = read_scores(semantic_path)
    if keys != semantic_keys:
        raise ValueError("experts have different score rows or row order")
    _, ancestors, splits, labels, generators, _ = map(np.array, zip(*keys))
    calibration = (splits == "calibration") & (labels == 0)
    evaluation = splits == "development_test"
    if len(set(ancestors[calibration])) != calibration.sum():
        raise ValueError("real calibration requires one clip per ancestor")
    ensemble = .5 * (standardized(temporal, calibration) + standardized(semantic, calibration))
    scores = np.stack([temporal, semantic, ensemble], axis=1)
    groups = sorted(set(generators[evaluation & (labels == 1)]))
    real = evaluation & (labels == 0)
    fake = evaluation & (labels == 1)
    fake_groups = [fake & (generators == group) for group in groups]
    if not real.any() or not fake_groups:
        raise ValueError("both evaluation classes required")
    report = dict(axes=["temporal", "semantic", "equal_weight"], calibration_real_n=int(calibration.sum()),
                  real_n=int(real.sum()), fake_n=int(fake.sum()), generator_names=groups,
                  generator_macro_auc=[macro_auc(column, real, fake_groups) for column in scores.T],
                  temporal_sha256=digest(temporal_path), semantic_sha256=digest(semantic_path),
                  working_points={}, paired_seed=seed, paired_draws=draws)
    # Reuse the same sampled ancestors across all experts and thresholds.
    _, group_index = np.unique(ancestors[evaluation], return_inverse=True)
    n = int(group_index.max()) + 1
    if draws < 1 or n < 2:
        raise ValueError("need positive bootstrap draws and at least two evaluation ancestors")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    report["evaluation_ancestors"] = n
    evaluation_real = real[evaluation]
    evaluation_fake = fake[evaluation]

    def group_sum(values):
        totals = np.zeros((n, values.shape[1]))
        np.add.at(totals, group_index, values)
        return totals

    denominators = group_sum(np.column_stack((evaluation_real, evaluation_fake)))
    totals = weights @ denominators
    valid = (totals > 0).all(1)
    if not valid.any():
        raise ValueError("bootstrap samples omitted at least one class")
    report["paired_draws_with_both_classes"] = int(valid.sum())

    for alpha in (.01, .05):
        ordered = np.sort(scores[calibration], axis=0)
        cut = ordered[int(np.ceil((1 - alpha) * len(ordered))) - 1]
        detected = scores > cut
        eval_decisions = detected[evaluation]
        fpr = detected[real].mean(0)
        recall = detected[fake].mean(0)
        fp = weights[valid] @ group_sum(eval_decisions * evaluation_real[:, None])
        tp = weights[valid] @ group_sum(eval_decisions * evaluation_fake[:, None])
        false_positive_rates = fp / totals[valid, 0, None]
        true_positive_rates = tp / totals[valid, 1, None]
        report["working_points"][str(alpha)] = dict(
            thresholds=cut.tolist(), fpr=fpr.tolist(), recall=recall.tolist(),
            recall_by_generator={g: detected[mask].mean(0).tolist()
                                 for g, mask in zip(groups, fake_groups)},
            fusion_minus_semantic_fpr=float(fpr[2] - fpr[1]),
            fusion_minus_semantic_recall=float(recall[2] - recall[1]),
            paired_fpr_delta_95=np.quantile(false_positive_rates[:, 2] - false_positive_rates[:, 1],
                                            [.025, .975]).tolist(),
            paired_recall_delta_95=np.quantile(true_positive_rates[:, 2] - true_positive_rates[:, 1],
                                               [.025, .975]).tolist(),
            temporal_hits_among_semantic_misses=int((fake & ~detected[:, 1] & detected[:, 0]).sum()),
            fusion_hits_among_semantic_misses=int((fake & ~detected[:, 1] & detected[:, 2]).sum()),
            semantic_hits_lost_after_fusion=int((fake & detected[:, 1] & ~detected[:, 2]).sum()),
            new_real_false_positives_after_fusion=int((real & ~detected[:, 1] & detected[:, 2]).sum()),
            semantic_false_positives_removed=int((real & detected[:, 1] & ~detected[:, 2]).sum()),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("temporal", type=Path)
    parser.add_argument("semantic", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=68917)
    args = parser.parse_args()
    report = compare(args.temporal, args.semantic, args.bootstrap, args.seed)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
