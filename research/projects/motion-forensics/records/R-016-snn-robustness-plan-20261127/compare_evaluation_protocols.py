"""Compare published evaluation metrics on existing development predictions."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rank_metrics(real, generated):
    ordered = sorted(real)
    auc = sum((bisect_left(ordered, x) + bisect_right(ordered, x)) / 2 for x in generated)
    real_counts, fake_counts = Counter(real), Counter(generated)
    tp = fp = area = 0
    for score in sorted(real_counts.keys() | fake_counts.keys(), reverse=True):
        tp += fake_counts[score]
        fp += real_counts[score]
        area += fake_counts[score] * tp / (tp + fp)
    return dict(auroc=auc / (len(real) * len(generated)), ap=area / len(generated))


def operating_point(real, generated, threshold):
    fp = sum(x > threshold for x in real)
    tp = sum(x > threshold for x in generated)
    return dict(fp=fp, real_n=len(real), tp=tp, fake_n=len(generated),
                fpr=fp / len(real), tpr=tp / len(generated),
                accuracy=(len(real) - fp + tp) / (len(real) + len(generated)),
                balanced_accuracy=(1 - fp / len(real) + tp / len(generated)) / 2)


def percentile(scores, q):
    ordered = sorted(scores)
    position = q * (len(ordered) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (position - lo) * (ordered[hi] - ordered[lo])


def genvideo(path):
    rows = read_rows(path)
    ancestors, hashes = set(), set()
    for row in rows:
        if row["condition"] != "original" or row["ancestor_id"] in ancestors or row["video_sha256"] in hashes:
            raise ValueError(f"unexpected condition or repeated asset in {path}")
        if not math.isfinite(row["logit"]):
            raise ValueError(f"nonfinite score in {path}")
        ancestors.add(row["ancestor_id"])
        hashes.add(row["video_sha256"])
    calibration = sorted(r["logit"] for r in rows if r["split"] == "calibration" and r["label"] == 0)
    test = [r for r in rows if r["split"] == "development_test"]
    real = [r["logit"] for r in test if r["label"] == 0]
    generated = defaultdict(list)
    for row in test:
        if row["label"] == 1:
            generated[row["generator"]].append(row["logit"])
    if len(calibration) != 100 or len(real) != 150 or len(generated) != 10:
        raise ValueError(f"unexpected GenVideo coverage in {path}")
    thresholds = {"trace_eval_5pct": percentile(real, 0.95)}
    for alpha in (0.05, 0.01):
        thresholds[f"fixed_calibration_{alpha:.0%}"] = calibration[math.ceil((1 - alpha) * len(calibration)) - 1]
    by_generator = {}
    for name, scores in sorted(generated.items()):
        by_generator[name] = dict(**rank_metrics(real, scores),
                                  operating_points={key: operating_point(real, scores, t)
                                                    for key, t in thresholds.items()})
    macro = {k: statistics.mean(row[k] for row in by_generator.values()) for k in ("auroc", "ap")}
    worst_name, worst = min(by_generator.items(), key=lambda item: item[1]["auroc"])
    return dict(calibration_n=len(calibration), thresholds=thresholds,
                calibration_fpr={k: sum(x > t for x in calibration) / len(calibration)
                                 for k, t in thresholds.items() if k.startswith("fixed_")},
                macro=macro, worst_auroc=dict(generator=worst_name, auroc=worst["auroc"]),
                by_generator=by_generator,
                macro_operating_points={k: {m: statistics.mean(row["operating_points"][k][m]
                                                               for row in by_generator.values())
                                            for m in ("fpr", "tpr", "accuracy", "balanced_accuracy")}
                                        for k in thresholds})


def cadet(path):
    conditions = ("original", "x264_crf23_default", "x264_crf38_default", "x265_crf28_default")
    groups = ("real", "HunyuanVideo", "Wan2.1_same_vae")
    scores = defaultdict(dict)
    for row in read_rows(path):
        if row["condition"] in conditions and row["generator"] in groups:
            index = (row["seed"], row["generator"], row["condition"])
            source = row["split_group_id"]
            score = row["scores"]["score"]
            if not source or source in scores[index] or not math.isfinite(score):
                raise ValueError(f"invalid CaDet row in {index}")
            scores[index][source] = score
    result = defaultdict(list)
    for seed in (0, 1, 2):
        reference = set(scores[seed, "real", "original"])
        if len(reference) != 24 or any(set(scores[seed, g, c]) != reference for g in groups for c in conditions):
            raise ValueError(f"CaDet cohort mismatch on seed {seed}")
        for fake in groups[1:]:
            clean = rank_metrics(list(scores[seed, "real", "original"].values()),
                                 list(scores[seed, fake, "original"].values()))["auroc"]
            for condition in conditions:
                real = list(scores[seed, "real", condition].values())
                generated = list(scores[seed, fake, condition].values())
                auc = rank_metrics(real, generated)["auroc"]
                point = operating_point(real, generated, percentile(real, 0.95))
                result[f"{fake}/{condition}"].append(dict(seed=seed, auroc=auc, delta_auroc=clean - auc,
                                                         trace_eval_5pct=point))
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    root = args.runs / "snn_mast_genvideo_n3_20261201"
    files = [root / "matched_3fps_seed2025" / f"{arm}.jsonl" for arm in ("i0d0", "i1d1")]
    comparison = args.runs / "prelim_p3_p7_20261125/predictions.jsonl"
    digests = {}
    for path in [*files, comparison]:
        with path.open("rb") as handle:
            digests[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    print(json.dumps(dict(input_sha256=digests, genvideo={p.stem: genvideo(p) for p in files},
                         cadet=cadet(comparison)), indent=2))


if __name__ == "__main__":
    main()
