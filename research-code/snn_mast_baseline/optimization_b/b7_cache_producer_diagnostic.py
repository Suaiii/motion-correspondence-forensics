"""Compare B4 replay inputs with the frozen producer RGB and residual tensors."""

from pathlib import Path
import json
import sys

import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
B4 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
RUN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/replay-v2"
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
sys.path.insert(0, str(RUN))

from b7_replay import deterministic_rows, feature_diff
from audit_native_windows import audit
from cache_native_pairs import normalize
from features import pixel_residual


def find_rows():
    found = {}
    for path in sorted((B4 / "chunks").glob("*/prepared.json")):
        prepared = json.loads(path.read_text())
        for position, row in enumerate(prepared["rows"]):
            found[row["sample_id"]] = (path.parent, position, row)
    return found


def main():
    _, _, selected, current = deterministic_rows()
    qualified = {
        row["sample_id"]: row
        for row in map(json.loads, QUALIFICATION.open())
        if row.get("eligible")
    }
    frozen = find_rows()
    results = []
    missing_producer_rgb = []
    for row in selected:
        producer_chunk, position, producer_row = frozen[row["sample_id"]]
        if not (producer_chunk / "rgb.pt").is_file():
            missing_producer_rgb.append({
                "sample_id": row["sample_id"],
                "chunk": str(producer_chunk.relative_to(B4)),
            })
            continue
        stored = torch.load(producer_chunk / "rgb.pt", map_location="cpu",
                            mmap=True, weights_only=True)
        producer_rgb = stored[0][1::2][position]
        live = audit(qualified[row["sample_id"]])
        replay_rgb = normalize(live, exact_grid=True)
        cached_residual = current["residual"][row["cache_index"], :, :5]
        producer_residual = pixel_residual(producer_rgb.unsqueeze(0))[0]
        replay_residual = pixel_residual(replay_rgb.unsqueeze(0))[0]
        rgb_max, rgb_cos = feature_diff(producer_rgb, replay_rgb)
        producer_max, producer_cos = feature_diff(cached_residual, producer_residual)
        replay_max, replay_cos = feature_diff(cached_residual, replay_residual)
        results.append({
            "sample_id": row["sample_id"],
            "chunk": str(producer_chunk.relative_to(B4)),
            "rgb_max_abs_producer_vs_replay": rgb_max,
            "rgb_min_cosine_producer_vs_replay": rgb_cos,
            "cached_residual_max_abs_producer": producer_max,
            "cached_residual_min_cosine_producer": producer_cos,
            "cached_residual_max_abs_replay": replay_max,
            "cached_residual_min_cosine_replay": replay_cos,
            "producer_rgb_sha256": producer_row["original_rgb_sha256"],
        })
    output = {
        "status": "producer_compared",
        "rows": results,
        "missing_producer_rgb": missing_producer_rgb,
        "producer_path": "b4_cross_render_v1/chunks/*/rgb.pt",
        "detector_scores_computed": False,
        "weights_updated": False,
    }
    (RUN / "cache-producer-diagnostic.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "rows": len(results),
        "max_rgb_diff": max((item["rgb_max_abs_producer_vs_replay"] for item in results), default=None),
        "max_producer_residual_diff": max(
            (item["cached_residual_max_abs_producer"] for item in results), default=None),
        "max_replay_residual_diff": max(
            (item["cached_residual_max_abs_replay"] for item in results), default=None),
        "missing_producer_rgb": len(output["missing_producer_rgb"]),
    }))


if __name__ == "__main__":
    main()
