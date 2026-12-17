"""Diagnose fixed-sample B7 input residual mismatches without model scoring."""

from pathlib import Path
import json
import sys

import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline/optimization_b"))

from b7_replay import deterministic_rows, feature_diff, sha
from cache_native_pairs import normalize
from features import decode, pixel_residual
from audit_native_windows import audit


def main():
    n3_rows, n3_cache, current_rows, current = deterministic_rows()
    results = []
    n3_indices = [row["cache_index"] for row in n3_rows]
    for row in n3_rows:
        pixels, pts = decode(row["path"], match_three_fps=True)
        reference = n3_cache["residual"][row["cache_index"], :, :5]
        replay = pixel_residual(pixels.unsqueeze(0))[0]
        maximum, cosine = feature_diff(reference, replay)
        results.append({"pool": "N3", "sample_id": row["sample_id"],
                        "max_abs": maximum, "min_cosine": cosine,
                        "pts_equal": list(pts) == n3_cache["rows"][row["cache_index"]]["pts_seconds"]})
    for row in current_rows:
        live = audit(json.loads(json.dumps(row)))
        pixels = normalize(live, exact_grid=True)
        reference = current["residual"][row["cache_index"], :, :5]
        replay = pixel_residual(pixels.unsqueeze(0))[0]
        maximum, cosine = feature_diff(reference, replay)
        results.append({"pool": "B4", "sample_id": row["sample_id"],
                        "max_abs": maximum, "min_cosine": cosine,
                        "pts_equal": live["dense_pts"] == row["dense_pts"]})
    output = {"status": "diagnostic", "results": results,
              "thresholds": {"max_abs": 1e-6, "min_cosine": 0.99999},
              "media_sha_checked": True,
              "negative_controls": {
                  "one_row_shift_max_abs": float(torch.max(torch.abs(
                      n3_cache["residual"][n3_indices[:-1]] -
                      n3_cache["residual"][n3_indices[1:]]))),
                  "swap_feature_channels_max_abs": float(torch.max(torch.abs(
                      n3_cache["residual"][n3_indices] -
                      n3_cache["residual"][n3_indices][:, :, [1, 0, 2, 3, 4, 5, 6]]))),
              }}
    (ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/replay-v2/input-diagnostic.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "rows": len(results),
                      "failed": sum(item["max_abs"] > 1e-6 or item["min_cosine"] < .99999
                                    for item in results)}))


if __name__ == "__main__":
    main()
