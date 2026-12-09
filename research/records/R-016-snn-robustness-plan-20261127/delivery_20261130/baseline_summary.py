"""Summarize paired 2×2 baseline predictions on the fixed O/V development split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

ARM_NAMES = ("i0d0", "i0d1", "i1d0", "i1d1")
SEEDS = (2025, 2026, 2027)


def read_predictions(path, receipt):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    pairs = defaultdict(list)
    split_by_ancestor = {}
    for row in rows:
        ancestor = row["ancestor_id"]
        split = row["split"]
        if split_by_ancestor.setdefault(ancestor, split) != split:
            raise ValueError(f"ancestry leakage in {path}")
        if row["prediction"] != int(row["logit"] > receipt["threshold"]):
            raise ValueError(f"invalid threshold decision in {path}")
        if split == "development_test":
            pairs[row["condition"]].append(row)
    calibration = [r["logit"] for r in rows if r["split"] == "calibration"
                   and r["condition"] == "original" and r["label"] == 0]
    if len(rows) != 720 or len(pairs) != 15 or len(calibration) != 4:
        raise ValueError(f"wrong denominators in {path}")
    if max(calibration) != receipt["threshold"]:
        raise ValueError(f"wrong clean calibration threshold in {path}")
    result = {}
    for condition, group in pairs.items():
        real = [r["prediction"] for r in group if r["label"] == 0]
        fake = [r["prediction"] for r in group if r["label"] == 1]
        if len(real) != 4 or len(fake) != 4:
            raise ValueError(f"wrong per-condition denominators in {path}")
        result[condition] = dict(fpr=mean(real), recall=mean(fake))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results, contrasts = {}, {}
    for seed in SEEDS:
        output = args.root / f"seed{seed}"
        runs = {}
        for arm in (*ARM_NAMES, "ann_reference"):
            receipt = json.loads((output / f"{arm}.json").read_text())
            runs[arm] = dict(receipt=receipt,
                             conditions=read_predictions(output / f"{arm}.jsonl", receipt))
        matched = [runs[arm]["receipt"] for arm in ARM_NAMES]
        for key in ("parameters", "updates", "seed", "cache_sha256"):
            if len({r[key] for r in matched}) != 1:
                raise ValueError(f"mismatched {key} for seed {seed}")
        results[seed] = runs
        contrasts[seed] = {}
        for condition in runs["i0d0"]["conditions"]:
            contrasts[seed][condition] = {}
            for metric in ("fpr", "recall"):
                a, b, c, d = [runs[arm]["conditions"][condition][metric] -
                              runs[arm]["conditions"]["original"][metric] for arm in ARM_NAMES]
                contrasts[seed][condition][metric] = dict(
                    discrete=((b-a)+(d-c))/2, integration=((c-a)+(d-b))/2,
                    interaction=(d-c)-(b-a))
    print(json.dumps(dict(runs=results, contrasts=contrasts), indent=2))


if __name__ == "__main__":
    main()
