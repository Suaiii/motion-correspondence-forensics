"""Calibrate N3 heads on an independent real ancestor cohort and re-evaluate N3 development."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from run import digest
from train_temporal import make_scoring_model, score_batch, statistic_features


ARMS = ("continuous", "atan", "scaled", "statistics", "semantic")
HEADS = ARMS + ("equal_weight_fusion",)


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def row_key(row):
    return (row["sample_id"], row["ancestor_id"], row["split"], row["label"],
            row.get("generator"), row.get("real_source"), row["condition"])


def n3_path(root, seed, arm):
    if seed == 17:
        return root / "independent_long_seed17_v1" / f"{arm}" / f"{arm}.jsonl"
    return root / "independent_long_seeds29_43_v1" / f"seed{seed}" / arm / f"{arm}.jsonl"


def weight_path(root, seed, arm):
    if arm in {"statistics", "semantic"}:
        return root / "reference_3060_v1" / f"seed{seed}" / f"{arm}.pt"
    if seed == 17:
        return root / "independent_long_seed17_v1" / arm / f"{arm}.pt"
    return root / "independent_long_seeds29_43_v1" / f"seed{seed}" / arm / f"{arm}.pt"


def reference_path(root, seed, arm):
    return root / "reference_3060_v1" / f"seed{seed}" / f"{arm}.jsonl"


def load_rows(path):
    rows = read_jsonl(path)
    rows = [row for row in rows if row["condition"] == "original"]
    if len({row["ancestor_id"] for row in rows if row["split"] == "calibration"}) != sum(
            row["split"] == "calibration" and row["label"] == 0 for row in rows):
        raise ValueError(f"calibration data are not one real per ancestor in {path}")
    return rows


def score_calibration(cache, root, seed, device):
    scores = {}
    for arm in ARMS:
        if arm in {"statistics", "semantic"}:
            model_data = {"video": cache["video"]}
            if arm == "statistics":
                model_data["statistics"] = statistic_features(cache["residual"])
            else:
                model_data["semantic"] = cache["video"]
        else:
            model_data = cache
        model = make_scoring_model(arm, model_data, 2.0).to(device)
        model.load_state_dict(torch.load(weight_path(root, seed, arm), map_location="cpu",
                                         weights_only=True))
        model.eval()
        indices = torch.arange(len(cache["rows"]))
        output = []
        with torch.inference_mode():
            for batch in indices.split(8):
                output.append(score_batch(arm, model, model_data, batch, device).cpu())
        values = torch.cat(output).numpy().astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite external real calibration scores for seed {seed} {arm}")
        scores[arm] = values

    means = {arm: float(scores[arm].mean()) for arm in ("scaled", "semantic")}
    scales = {arm: float(scores[arm].std(ddof=0)) for arm in ("scaled", "semantic")}
    if any(value <= 0 or not math.isfinite(value) for value in scales.values()):
        raise ValueError("fusion calibration scores have invalid variance")
    scores["equal_weight_fusion"] = .5 * sum(
        (scores[arm] - means[arm]) / scales[arm] for arm in ("scaled", "semantic")
    )
    return scores, dict(means=means, population_std=scales)


def threshold(values, alpha):
    ordered = np.sort(values)
    return float(ordered[math.ceil((1 - alpha) * len(ordered)) - 1])


def clustered_intervals(ancestors, real, fake, detections, draws, seed):
    unique, group = np.unique(ancestors, return_inverse=True)
    n = len(unique)
    counts = np.zeros((n, 2 + 2 * detections.shape[1]), dtype=float)
    np.add.at(counts[:, 0], group, real.astype(float))
    np.add.at(counts[:, 1], group, fake.astype(float))
    np.add.at(counts[:, 2:2 + detections.shape[1]], group,
              detections * real[:, None])
    np.add.at(counts[:, 2 + detections.shape[1]:], group,
              detections * fake[:, None])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    totals = weights @ counts[:, :2]
    false_positives = weights @ counts[:, 2:2 + detections.shape[1]]
    true_positives = weights @ counts[:, 2 + detections.shape[1]:]
    valid = (totals[:, 0] > 0) & (totals[:, 1] > 0)
    fpr = false_positives[valid] / totals[valid, 0, None]
    recall = true_positives[valid] / totals[valid, 1, None]
    comparisons = {"scaled_minus_atan": (2, 1), "scaled_minus_statistics": (2, 3),
                   "fusion_minus_semantic": (5, 4)}
    return dict(
        evaluation_ancestors=n,
        draws=draws,
        draws_with_both_classes=int(valid.sum()),
        fpr_95=np.quantile(fpr, [.025, .975], axis=0).T.tolist(),
        recall_95=np.quantile(recall, [.025, .975], axis=0).T.tolist(),
        paired_deltas_95={name: dict(
            fpr=np.quantile(fpr[:, left] - fpr[:, right], [.025, .975]).tolist(),
            recall=np.quantile(recall[:, left] - recall[:, right], [.025, .975]).tolist(),
        ) for name, (left, right) in comparisons.items()},
    )


def evaluate_seed(cache, cache_path, root, seed, draws, bootstrap_seed, device):
    calibration_rows = cache["rows"]
    if (len(calibration_rows) < 100
            or any(row["split"] != "calibration" or row["label"] != 0
                   for row in calibration_rows)
            or len({r["ancestor_id"] for r in calibration_rows}) != len(calibration_rows)
            or len({r["sample_id"] for r in calibration_rows}) != len(calibration_rows)):
        raise ValueError("expected at least 100 unique real calibration ancestors")
    raw_cal, normalization = score_calibration(cache, root, seed, device)
    development_rows_by_head = {}
    for arm in ARMS:
        path = reference_path(root, seed, arm) if arm in {"statistics", "semantic"} else n3_path(root, seed, arm)
        development_rows_by_head[arm] = load_rows(path)
    reference = development_rows_by_head["scaled"]
    reference_keys = [row_key(row) for row in reference]
    for arm, rows in development_rows_by_head.items():
        if [row_key(row) for row in rows] != reference_keys:
            raise ValueError(f"N3 development rows differ for seed {seed} {arm}")

    development_scores = {
        arm: np.asarray([row["logit"] for row in development_rows_by_head[arm]], dtype=float)
        for arm in ARMS
    }
    fused_cal = .5 * sum(
        (raw_cal[arm] - normalization["means"][arm]) / normalization["population_std"][arm]
        for arm in ("scaled", "semantic")
    )
    fused_dev = .5 * sum(
        (development_scores[arm] - normalization["means"][arm]) / normalization["population_std"][arm]
        for arm in ("scaled", "semantic")
    )
    raw_cal["equal_weight_fusion"] = fused_cal
    development_scores["equal_weight_fusion"] = fused_dev

    split = np.asarray([row["split"] for row in reference])
    labels = np.asarray([row["label"] for row in reference], dtype=int)
    evaluation = split == "development_test"
    real = evaluation & (labels == 0)
    fake = evaluation & (labels == 1)
    ancestors = np.asarray([row["ancestor_id"] for row in reference])[evaluation]
    generators = np.asarray([row.get("generator") for row in reference], dtype=object)
    report = dict(seed=seed, calibration_n=len(calibration_rows), calibration_ancestors=len(calibration_rows),
                  calibration_source=calibration_rows[0]["real_source"],
                  calibration_feature_cache_sha256=digest(cache_path),
                  fusion_calibration_normalization=normalization,
                  development_score_sha256={arm: digest(path) for arm, path in {
                      **{a: (reference_path(root, seed, a) if a in {"statistics", "semantic"}
                             else n3_path(root, seed, a)) for a in ARMS}
                  }.items()}, working_points={})
    for alpha in (.01, .05):
        cuts = np.asarray([threshold(raw_cal[arm], alpha) for arm in HEADS])
        detections = np.column_stack([development_scores[arm] > cut
                                      for arm, cut in zip(HEADS, cuts)])
        dev_detections = detections[evaluation]
        calibration_fpr = [float(np.mean(raw_cal[arm] > cut)) for arm, cut in zip(HEADS, cuts)]
        fpr = detections[real].mean(axis=0)
        recall = detections[fake].mean(axis=0)
        by_generator = {
            name: detections[fake & (generators == name)].mean(axis=0).tolist()
            for name in sorted(set(generators[fake]))
        }
        intervals = clustered_intervals(ancestors, real[evaluation], fake[evaluation],
                                         dev_detections, draws, bootstrap_seed + int(alpha * 10000) + seed)
        report["working_points"][str(alpha)] = dict(
            thresholds=cuts.tolist(), calibration_fpr=calibration_fpr,
            n3_development_fpr=fpr.tolist(), n3_development_recall=recall.tolist(),
            n3_recall_by_generator=by_generator,
            n3_ancestor_paired_intervals=intervals,
            scaled_minus_atan_fpr=float(fpr[2] - fpr[1]),
            scaled_minus_atan_recall=float(recall[2] - recall[1]),
            fusion_minus_semantic_fpr=float(fpr[5] - fpr[4]),
            fusion_minus_semantic_recall=float(recall[5] - recall[4]),
        )
    return report, raw_cal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scores_output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=917031)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists() or args.scores_output.exists():
        raise FileExistsError("refusing to overwrite calibration score outputs")
    torch.set_num_threads(2)
    cache = torch.load(args.cache, weights_only=True, map_location="cpu")
    reports = []
    score_rows = []
    for seed in args.seeds:
        report, scores = evaluate_seed(cache, args.cache, args.run_root, seed, args.bootstrap,
                                       args.bootstrap_seed, args.device)
        reports.append(report)
        for row_index, row in enumerate(cache["rows"]):
            score_rows.append(dict(seed=seed, sample_id=row["sample_id"],
                                   ancestor_id=row["ancestor_id"], label=0,
                                   scores={head: float(scores[head][row_index]) for head in HEADS}))
    with args.scores_output.open("x") as stream:
        for row in score_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    result = dict(seeds=reports, heads=list(HEADS), calibration_pool_size=len(cache["rows"]),
                  openvidhd_scores_sha256=digest(args.scores_output),
                  calibration_cache_sha256=digest(args.cache),
                  calibration_manifest_sha256=cache["source"]["manifest_sha256"],
                  source_code_sha256={name: digest(Path(__file__).with_name(name))
                                      for name in ("score_external_real_calibration.py",
                                                   "model.py", "train_temporal.py")},
                  thresholds_frozen_on_calibration_only=True,
                  scope="cross-source threshold transport diagnostic; N3 development remains an internal development split")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
