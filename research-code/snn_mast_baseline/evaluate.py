"""Compute frozen-threshold and paired degradation metrics from baseline logits."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path

from run import audit_rows


def auc(real, fake):
    if not real or not fake:
        return None
    ordered = sorted(real)
    return sum((bisect_left(ordered, positive) + bisect_right(ordered, positive)) / 2
               for positive in fake) / (len(real) * len(fake))


def summarize(rows, clean, *, evaluation_only=False):
    audit_rows(rows, evaluation_only=evaluation_only)
    cuts = {r["threshold"] for r in rows}
    if len(cuts) != 1 or not all(math.isfinite(r["logit"]) for r in rows):
        raise ValueError("expected finite logits and one frozen threshold")
    threshold = cuts.pop()
    if not math.isfinite(threshold):
        raise ValueError("nonfinite threshold")
    cal = [r for r in rows if r["split"] == "calibration" and r["condition"] == clean and r["label"] == 0]
    if not cal:
        raise ValueError("missing clean calibration reals")
    if threshold not in {r["logit"] for r in cal}:
        raise ValueError("threshold must be a clean calibration order statistic")
    if any(int(r["prediction"]) != int(r["logit"] > threshold) for r in rows):
        raise ValueError("prediction differs from the frozen threshold rule")
    by_condition = defaultdict(list)
    for row in rows:
        if row["split"] == "development_test":
            by_condition[row["condition"]].append(row)
    if clean not in by_condition:
        raise ValueError("missing clean development condition")
    clean_fake = [r["logit"] for r in by_condition[clean] if r["label"] == 1]
    calibration_scores = sorted(r["logit"] for r in cal)
    operating_thresholds = {
        f"{alpha:.0%}": calibration_scores[math.ceil((1 - alpha) * len(cal)) - 1]
        for alpha in (0.01, 0.05)
    }
    output = {}
    for condition, group in sorted(by_condition.items()):
        real = [r["logit"] for r in group if r["label"] == 0]
        fake = [r["logit"] for r in group if r["label"] == 1]
        by_generator = defaultdict(list)
        for row in group:
            if row["label"] == 1 and row.get("generator"):
                by_generator[row["generator"]].append(row["logit"])
        generator_metrics = {
            name: dict(n=len(scores), auroc=auc(real, scores),
                       recall={key: sum(x > cut for x in scores) / len(scores)
                               for key, cut in operating_thresholds.items()})
            for name, scores in sorted(by_generator.items())
        }
        generator_aucs = [row["auroc"] for row in generator_metrics.values() if row["auroc"] is not None]
        by_real_source = defaultdict(list)
        for row in group:
            if row["label"] == 0 and row.get("real_source"):
                by_real_source[row["real_source"]].append(row)
        per_source = {
            source: dict(n=len(items), ancestors=len({r["ancestor_id"] for r in items}),
                         fpr=sum(r["logit"] > threshold for r in items) / len(items))
            for source, items in sorted(by_real_source.items())
        }
        output[condition] = dict(real_n=len(real), fake_n=len(fake),
                                 real_ancestors=len({r["ancestor_id"] for r in group if r["label"] == 0}),
                                 fpr_by_real_source=per_source,
                                 fpr=sum(x > threshold for x in real) / len(real) if real else None,
                                 recall=sum(x > threshold for x in fake) / len(fake) if fake else None,
                                 by_generator=generator_metrics,
                                 generator_macro_auc=sum(generator_aucs) / len(generator_aucs) if generator_aucs else None,
                                 worst_generator_auc=min(generator_aucs, default=None),
                                 operating_points={
                                     key: dict(fp=sum(x > cut for x in real), tp=sum(x > cut for x in fake),
                                               fpr=sum(x > cut for x in real) / len(real) if real else None,
                                               recall=sum(x > cut for x in fake) / len(fake) if fake else None,
                                               fpr_by_real_source={
                                                   source: sum(r["logit"] > cut for r in items) / len(items)
                                                   for source, items in sorted(by_real_source.items())
                                               })
                                     for key, cut in operating_thresholds.items()
                                 },
                                 processed_real_vs_clean_fake_auc=auc(real, clean_fake),
                                 same_condition_auc=auc(real, fake))
    return dict(threshold=threshold, calibration_n=len(cal), operating_thresholds=operating_thresholds,
                conditions=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--clean", default="original")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    results = {str(path): summarize([json.loads(line) for line in path.read_text().splitlines()], args.clean,
                                    evaluation_only=args.evaluation_only)
               for path in args.predictions}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
