"""Check whether original PTS lag is associated with scores within real videos."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import statistics

from audit_native_windows import file_hash, read_jsonl
from evaluate import auc


def ranks(values):
    """Average ranks for tied observations."""
    ordered = sorted(values)
    return [auc(ordered, [value]) for value in values]


def measure(evidence, trials):
    windows = [r for r in read_jsonl(evidence) if r["eligible"]
               and r["split"] == "development_test" and r["label"] == 0]
    if len({r["ancestor_id"] for r in windows}) != len(windows):
        raise ValueError("expected one real per ancestor")
    lag_by_sample = {}
    for row in windows:
        base = Fraction(row["stream"]["time_base"])
        lag = max(Fraction(j, 8) - (p - row["window_start_pts"]) * base
                  for j, p in enumerate(row["dense_pts"]))
        key = (row["sample_id"], row["ancestor_id"], row["expected_sha256"])
        lag_by_sample[key] = lag
    keys = sorted(lag_by_sample)
    lag = [lag_by_sample[key] for key in keys]
    lag_rank = ranks(lag)
    summary = {}
    for trial in ("dense_dense", "dense_sparse", "sparse_sparse", "sparse_dense"):
        for arm in ("i0d0", "i0d1", "i1d0", "i1d1"):
            path = trials / trial / f"{arm}.jsonl"
            rows = [r for r in read_jsonl(path)
                    if r["split"] == "development_test" and r["label"] == 0]
            by_sample = {(r["sample_id"], r["ancestor_id"], r["expected_sha256"]): r["logit"]
                         for r in rows}
            if len(rows) != len(keys) or set(by_sample) != set(keys):
                raise ValueError("evaluation real identities differ from timing evidence")
            logits = [by_sample[key] for key in keys]
            score_rank = ranks(logits)
            rho = statistics.correlation(lag_rank, score_rank) if len(set(score_rank)) > 1 else None
            summary[f"{trial}/{arm}"] = dict(spearman_lag_logit=rho,
                                            predictions_sha256=file_hash(path))
    return dict(real_ancestors=len(keys), exact_grid=sum(x == 0 for x in lag),
                distinct_lags=len(set(lag)), timing_evidence_sha256=file_hash(evidence),
                scores=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.evidence, args.trials), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
