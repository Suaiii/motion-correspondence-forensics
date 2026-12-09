"""Summarize source timing and measure a metadata-only lag shortcut."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

from audit_native_windows import file_hash, read_jsonl
from evaluate import auc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    rows = read_jsonl(args.evidence)
    groups = defaultdict(list)
    lags = defaultdict(list)
    for row in rows:
        if not row["eligible"]:
            continue
        source = row["generator"] or row["real_source"]
        base = Fraction(row["stream"]["time_base"])
        dense = [(point - row["window_start_pts"]) * base for point in row["dense_pts"]]
        sparse = [(point - row["window_start_pts"]) * base for point in row["sparse_pts"]]
        delay = [Fraction(step, 8) - point for step, point in enumerate(dense)]
        if (len(dense) != 8 or dense != sorted(set(dense)) or min(delay) < 0
                or sparse != [dense[i] for i in (0, 0, 2, 2, 4, 4, 6, 6)]):
            raise ValueError("invalid native grid or sparse repeat mapping")
        groups[source].append((row["stream"]["avg_frame_rate"], max(delay), dense[-1], sparse[-1]))
        if row["split"] == "development_test":
            lags[row["label"]].append(-max(delay))
    if not lags[0] or not lags[1]:
        raise ValueError("expected both evaluation classes")
    timing = {}
    for source, values in sorted(groups.items()):
        timing[source] = dict(
            n=len(values), native_avg_fps=Counter(row[0] for row in values),
            max_lag_ms=max(float(row[1]) * 1000 for row in values),
            dense_last_pts_ms=sorted({round(float(row[2]) * 1000, 6) for row in values}),
            sparse_last_pts_ms=sorted({round(float(row[3]) * 1000, 6) for row in values}),
        )
    result = dict(evidence_sha256=file_hash(args.evidence), groups=timing,
                  timing_only_development=dict(score="negative maximum lag from target grid",
                                               real_n=len(lags[0]), generated_n=len(lags[1]),
                                               auc=auc(lags[0], lags[1])))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
