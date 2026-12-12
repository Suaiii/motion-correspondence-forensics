"""Evaluate frozen N3 heads on the source-disjoint AIGVDBench native holdout."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluate import auc
from run import digest
import train_temporal
from train_temporal import make_scoring_model, score_batch, statistic_features


ARMS = ("continuous", "atan", "scaled", "statistics", "semantic")
HEADS = ARMS + ("equal_weight_fusion",)


def head_weight(run_root, seed, arm):
    if arm in {"statistics", "semantic"}:
        return run_root / "reference_3060_v1" / f"seed{seed}" / f"{arm}.pt"
    if seed == 17:
        return run_root / "independent_long_seed17_v1" / arm / f"{arm}.pt"
    return run_root / "independent_long_seeds29_43_v1" / f"seed{seed}" / arm / f"{arm}.pt"


def score_head(cache, run_root, seed, arm, device):
    if arm in {"statistics", "semantic"}:
        data = {"video": cache["video"]}
        if arm == "statistics":
            data["statistics"] = statistic_features(cache["residual"])
        else:
            data["semantic"] = cache["video"]
    else:
        data = cache
    model = make_scoring_model(arm, data, 2.0).to(device)
    model.load_state_dict(torch.load(head_weight(run_root, seed, arm),
                                     map_location="cpu", weights_only=True))
    model.eval()
    scores = []
    with torch.inference_mode():
        for indices in torch.arange(len(cache["rows"])).split(8):
            scores.append(score_batch(arm, model, data, indices, device).cpu())
    result = torch.cat(scores).numpy().astype(float)
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite frozen-head scores: seed={seed} arm={arm}")
    return result


def quantile_threshold(scores, alpha):
    ordered = np.sort(scores)
    return float(ordered[math.ceil((1 - alpha) * len(ordered)) - 1])


def grouped_rate_intervals(ancestors, real, fake, detections, draws, seed):
    unique, group = np.unique(ancestors, return_inverse=True)
    n = len(unique)
    heads = detections.shape[1]
    counts = np.zeros((n, 2 + 2 * heads), dtype=float)
    np.add.at(counts[:, 0], group, real.astype(float))
    np.add.at(counts[:, 1], group, fake.astype(float))
    np.add.at(counts[:, 2:2 + heads], group, detections * real[:, None])
    np.add.at(counts[:, 2 + heads:], group, detections * fake[:, None])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    totals = weights @ counts[:, :2]
    false_positives = weights @ counts[:, 2:2 + heads]
    true_positives = weights @ counts[:, 2 + heads:]
    valid = (totals[:, 0] > 0) & (totals[:, 1] > 0)
    fpr = false_positives[valid] / totals[valid, 0, None]
    recall = true_positives[valid] / totals[valid, 1, None]
    return dict(evaluation_ancestors=n, draws=draws, draws_with_both_classes=int(valid.sum()),
                fpr_95=np.quantile(fpr, [.025, .975], axis=0).T.tolist(),
                recall_95=np.quantile(recall, [.025, .975], axis=0).T.tolist(),
                paired_deltas_95={name: dict(
                    fpr=np.quantile(fpr[:, left] - fpr[:, right], [.025, .975]).tolist(),
                    recall=np.quantile(recall[:, left] - recall[:, right], [.025, .975]).tolist())
                    for name, (left, right) in {
                        "scaled_minus_atan": (2, 1),
                        "scaled_minus_statistics": (2, 3),
                        "fusion_minus_semantic": (5, 4),
                    }.items()})


def macro_auc(scores, real, generated_by_arm):
    return float(np.mean([auc(scores[real].tolist(), scores[mask].tolist())
                          for mask in generated_by_arm]))


def macro_auc_intervals(ancestors, real, generated_by_arm, scores, draws, seed):
    unique, group = np.unique(ancestors, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    values = np.zeros((draws, scores.shape[1]), dtype=float)
    for generated in generated_by_arm:
        real_scores = scores[real]
        fake_scores = scores[generated]
        matrix = (fake_scores[None, :] > real_scores[:, None]).astype(float)
        matrix += .5 * (fake_scores[None, :] == real_scores[:, None])
        class_group = group[real]
        if not np.array_equal(class_group, group[generated]):
            raise ValueError("paired test ancestors or class order differs across generators")
        weighted_pairs = np.einsum("dr,rfh->dfh", weights, matrix)
        source_draws = weights.sum(axis=1)
        values += (weighted_pairs * weights[:, :, None]).sum(axis=1) / (
            source_draws ** 2)[:, None]
    values /= len(generated_by_arm)
    comparisons = {"scaled_minus_atan": (2, 1),
                   "scaled_minus_statistics": (2, 3),
                   "fusion_minus_semantic": (5, 4)}
    return dict(
        macro_auc_95=np.quantile(values, [.025, .975], axis=0).T.tolist(),
        paired_deltas_95={name: np.quantile(values[:, left] - values[:, right],
                                             [.025, .975]).tolist()
                          for name, (left, right) in comparisons.items()},
    )


def evaluate(cache, cache_path, run_root, seeds, draws, seed_base, device):
    rows = cache["rows"]
    audit_ids = [row for row in rows if row["condition"] == "original"]
    if rows != audit_ids:
        raise ValueError("holdout cache contains non-original rows")
    calibration = np.array([row["split"] == "calibration" and row["label"] == 0
                            for row in rows])
    evaluation = np.array([row["split"] == "development_test" for row in rows])
    labels = np.array([row["label"] for row in rows], dtype=int)
    ancestors = np.array([row["ancestor_id"] for row in rows], dtype=object)
    if (calibration.sum() != 400 or len(set(ancestors[calibration])) != 400
            or set(labels[calibration]) != {0}):
        raise ValueError("expected 400 disjoint real calibration ancestors")
    eval_ancestors = ancestors[evaluation]
    unique_eval_ancestors = set(eval_ancestors)
    if len(unique_eval_ancestors) != 1000 or unique_eval_ancestors & set(ancestors[calibration]):
        raise ValueError("expected 1000 evaluation ancestors disjoint from calibration")
    generator_names = sorted({row["generator"] for row in rows if row["label"] == 1})
    if generator_names != ["HunyuanVideo", "Wan2.1"]:
        raise ValueError(f"unexpected evaluation generators: {generator_names}")
    real = evaluation & (labels == 0)
    generated_by_arm = [evaluation & (labels == 1)
                        & np.array([row.get("generator") == name for row in rows])
                        for name in generator_names]
    if (real.sum() != 1000 or any(mask.sum() != 1000 for mask in generated_by_arm)
            or any(set(ancestors[real]) != set(ancestors[mask]) for mask in generated_by_arm)):
        raise ValueError("evaluation must contain paired real and both generated arms for 1000 ancestors")

    reports = []
    score_rows = []
    for seed in seeds:
        raw = {arm: score_head(cache, run_root, seed, arm, device) for arm in ARMS}
        means = {arm: float(raw[arm][calibration].mean()) for arm in ("scaled", "semantic")}
        scales = {arm: float(raw[arm][calibration].std(ddof=0)) for arm in ("scaled", "semantic")}
        if any(not np.isfinite(scale) or scale <= 0 for scale in scales.values()):
            raise ValueError("equal-weight fusion has invalid calibration variance")
        raw["equal_weight_fusion"] = .5 * sum(
            (raw[arm] - means[arm]) / scales[arm] for arm in ("scaled", "semantic"))
        score_matrix = np.column_stack([raw[arm] for arm in HEADS])
        generator_auc = {name: [auc(score_matrix[real, i].tolist(),
                                    score_matrix[generated_by_arm[j], i].tolist())
                                for j, name in enumerate(generator_names)]
                         for i, name in enumerate(HEADS)}
        macro_points = np.asarray([np.mean(generator_auc[head]) for head in HEADS])
        auc_intervals = macro_auc_intervals(
            ancestors[evaluation], real[evaluation],
            [mask[evaluation] for mask in generated_by_arm],
            score_matrix[evaluation], draws, seed_base + seed)

        report = dict(seed=seed, calibration_ancestors=int(calibration.sum()),
                      evaluation_ancestors=len(unique_eval_ancestors),
                      generator_names=generator_names, heads=list(HEADS),
                      macro_auc_by_head=dict(zip(HEADS, macro_points.tolist())),
                      auc_by_generator={head: dict(zip(generator_names, values))
                                        for head, values in generator_auc.items()},
                      macro_auc_ancestor_paired_intervals=auc_intervals,
                      fusion_calibration_normalization=dict(means=means, population_std=scales),
                      working_points={})
        for alpha in (.01, .05):
            thresholds = np.array([quantile_threshold(raw[arm][calibration], alpha)
                                   for arm in HEADS])
            detected = score_matrix > thresholds
            eval_detections = detected[evaluation]
            fpr = detected[real].mean(axis=0)
            recall = detected[labels == 1].mean(axis=0)
            intervals = grouped_rate_intervals(
                ancestors[evaluation], real[evaluation],
                (labels[evaluation] == 1), eval_detections, draws,
                seed_base + seed + int(alpha * 10000))
            report["working_points"][str(alpha)] = dict(
                thresholds_by_head=dict(zip(HEADS, thresholds.tolist())),
                calibration_fpr_by_head={head: float((raw[head][calibration] > cut).mean())
                                         for head, cut in zip(HEADS, thresholds)},
                evaluation_fpr_by_head=dict(zip(HEADS, fpr.tolist())),
                evaluation_recall_by_head=dict(zip(HEADS, recall.tolist())),
                recall_by_generator={name: {head: float(detected[mask].mean())
                                            for head in HEADS}
                                     for name, mask in zip(generator_names, generated_by_arm)},
                ancestor_paired_intervals=intervals,
            )
        reports.append(report)
        for index, row in enumerate(rows):
            score_rows.append(dict(seed=seed, sample_id=row["sample_id"],
                                   ancestor_id=row["ancestor_id"], split=row["split"],
                                   label=row["label"], generator=row["generator"],
                                   scores={head: float(raw[head][index]) for head in HEADS}))
    return reports, score_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scores_output", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=971021)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() or args.scores_output.exists():
        raise FileExistsError("refusing to overwrite final holdout score outputs")
    torch.set_num_threads(2)
    cache = torch.load(args.cache, weights_only=True, map_location="cpu")
    reports, score_rows = evaluate(cache, args.cache, args.run_root, args.seeds,
                                   args.bootstrap, args.bootstrap_seed, args.device)
    with args.scores_output.open("x") as stream:
        for row in score_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = dict(
        calibration_source="AIGVDBench official test-only source IDs, disjoint by source ancestor",
        calibration_ancestors=400,
        evaluation_ancestors=1000,
        evaluation_generators=["HunyuanVideo", "Wan2.1"],
        minimum_meaningful_macro_auc_effect=0.01,
        frozen_n3_head_weights=True,
        thresholds_frozen_on_calibration_only=True,
        bootstrap=dict(draws=args.bootstrap, seed_base=args.bootstrap_seed,
                       unit="paired YouTube source ancestor", interval_scope="conditional on frozen N3 checkpoints"),
        source_cache_sha256=digest(args.cache),
        source_code_sha256={
            "score_aigvdb_native_holdout_frozen.py": digest(Path(__file__)),
            "model.py": digest(Path(train_temporal.__file__).with_name("model.py")),
            "train_temporal.py": digest(Path(train_temporal.__file__)),
        },
        per_seed=reports,
        raw_source_videos_features_weights_and_per_row_scores_cloud_only=True,
        interpretation="independent source-ancestor clean evaluation of N3-frozen heads; does not estimate propagation robustness",
        score_rows_sha256=digest(args.scores_output),
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
