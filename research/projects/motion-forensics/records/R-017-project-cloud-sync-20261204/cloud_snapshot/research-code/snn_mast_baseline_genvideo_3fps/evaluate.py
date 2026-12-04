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


def summarize(rows, clean):
    audit_rows(rows)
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
    output = {}
    for condition, group in sorted(by_condition.items()):
        real = [r["logit"] for r in group if r["label"] == 0]
        fake = [r["logit"] for r in group if r["label"] == 1]
        output[condition] = dict(real_n=len(real), fake_n=len(fake),
                                 real_ancestors=len({r["ancestor_id"] for r in group if r["label"] == 0}),
                                 fpr=sum(x > threshold for x in real) / len(real) if real else None,
                                 recall=sum(x > threshold for x in fake) / len(fake) if fake else None,
                                 processed_real_vs_clean_fake_auc=auc(real, clean_fake),
                                 same_condition_auc=auc(real, fake))
    return dict(threshold=threshold, calibration_n=len(cal), conditions=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--clean", default="original")
    args = parser.parse_args()
    results = {str(path): summarize([json.loads(line) for line in path.read_text().splitlines()], args.clean)
               for path in args.predictions}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
