"""CPU-only sensitivity check for the frozen B7 input residual rows."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
STAGE_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/attempt-07-cpu-diagnostic"
B8_ROOT = STAGE_ROOT.parent
N3 = ROOT / "runs/r016_training_20261201/n3"
N3_PRODUCER = ROOT / "runs/r016_training_20261201/code"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B4 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1"
RUN = STAGE_ROOT / "results"
FEATURES_SHA = "5feffed13ea8a1f5505fc25c71488edd74cd95d1962f11d71e62924568c0a641"
N3_MANIFEST_SHA = "0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838"
N3_CACHE_SHA = "5b0998a8dacd7fde618fb72d9472c2b85dbb3aed9dd35c8c913af2c9f9ff06d9"
CURRENT_CACHE_SHA = "bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7"
QUALIFICATION_SHA = "2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622"
MAX_B8_BYTES = 1 << 30
MIN_FREE_BYTES = 40 * (1 << 30)
CONFIG = STAGE_ROOT / "B8_CPU_RESIDUAL_CONFIG_20261219.json"
sys.path[:0] = [
    str(N3_PRODUCER),
    str(STAGE_ROOT),
    str(ROOT / "research-code/snn_mast_baseline"),
    str(B4 / "research-code/snn_mast_baseline/optimization_b"),
]
from audit_native_windows import audit, read_jsonl
from cache_native_pairs import normalize
from features import decode, pixel_residual


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resource_guard():
    import shutil

    usage = shutil.disk_usage(B8_ROOT)
    total = sum(
        path.stat().st_size for path in B8_ROOT.rglob("*") if path.is_file()
    )
    if usage.free < MIN_FREE_BYTES:
        raise RuntimeError(f"cloud free-space stop line reached: {usage.free}")
    if total > MAX_B8_BYTES:
        raise RuntimeError(f"B8 root size stop line reached: {total}")
    return total, usage.free


def _preflight():
    config = json.loads(CONFIG.read_text())
    commit = (STAGE_ROOT / "commit").read_text().strip()
    if config["source_commit"] != commit:
        raise ValueError("diagnostic source commit differs from frozen config")
    if config["run_id"] != "b8_screen_replay_v1/attempt-07-cpu-diagnostic":
        raise ValueError("diagnostic run ID differs from frozen config")
    if config["preregistration_sha256"] != _sha(STAGE_ROOT / "B8_CPU_RESIDUAL_DIAGNOSTIC_20261219.md"):
        raise ValueError("diagnostic pre-registration SHA mismatch")
    if config["script_sha256"] != _sha(STAGE_ROOT / "b8_cpu_residual_diagnostic.py"):
        raise ValueError("diagnostic script SHA mismatch")
    for path, expected in (
        (N3 / "manifest.jsonl", N3_MANIFEST_SHA),
        (N3 / "features.pt", N3_CACHE_SHA),
        (CURRENT, CURRENT_CACHE_SHA),
        (QUALIFICATION, QUALIFICATION_SHA),
        (N3_PRODUCER / "features.py", FEATURES_SHA),
        (ROOT / "research-code/snn_mast_baseline/features.py", FEATURES_SHA),
    ):
        if _sha(path) != expected:
            raise ValueError(f"frozen input or source SHA mismatch: {path}")
    for name, expected in config["helper_sha256"].items():
        if _sha(STAGE_ROOT / name) != expected:
            raise ValueError(f"staged helper SHA mismatch: {name}")
    root_bytes, free_bytes = _resource_guard()
    if RUN.exists():
        raise FileExistsError(f"diagnostic result directory exists: {RUN}")
    return {
        "run_id": config["run_id"],
        "source_commit": commit,
        "script_sha256": _sha(STAGE_ROOT / "b8_cpu_residual_diagnostic.py"),
        "config_sha256": _sha(CONFIG),
        "preregistration_sha256": _sha(
            STAGE_ROOT / "B8_CPU_RESIDUAL_DIAGNOSTIC_20261219.md"
        ),
        "helper_sha256": config["helper_sha256"],
        "frozen_asset_sha256": {
            str(path): _sha(path) for path, _ in (
                (N3 / "manifest.jsonl", N3_MANIFEST_SHA),
                (N3 / "features.pt", N3_CACHE_SHA),
                (CURRENT, CURRENT_CACHE_SHA),
                (QUALIFICATION, QUALIFICATION_SHA),
                (N3_PRODUCER / "features.py", FEATURES_SHA),
                (ROOT / "research-code/snn_mast_baseline/features.py", FEATURES_SHA),
            )
        },
        "b8_root_bytes_before": root_bytes,
        "cloud_free_bytes_before": free_bytes,
        "results_directory_was_absent": True,
    }


def _tensor_sha(tensor):
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def _selected_rgb():
    manifest = read_jsonl(N3 / "manifest.jsonl")
    n3 = torch.load(N3 / "features.pt", map_location="cpu",
                    weights_only=True, mmap=True)
    current = torch.load(CURRENT, map_location="cpu",
                         weights_only=True, mmap=True)
    if _sha(N3 / "manifest.jsonl") != N3_MANIFEST_SHA:
        raise ValueError("N3 manifest SHA mismatch")
    if _sha(N3 / "features.pt") != N3_CACHE_SHA:
        raise ValueError("N3 cache SHA mismatch")
    if _sha(CURRENT) != CURRENT_CACHE_SHA:
        raise ValueError("current cache SHA mismatch")
    if _sha(QUALIFICATION) != QUALIFICATION_SHA:
        raise ValueError("qualification SHA mismatch")

    cache_index = {
        (row["sample_id"], row.get("condition", "original")): index
        for index, row in enumerate(n3["rows"])
    }
    n3_rows = []
    for role in ("kinetics400", "pika"):
        group = [
            row for row in manifest
            if row["split"] == "train"
            and (row.get("real_source") or row.get("generator")) == role
        ]
        group.sort(key=lambda row: hashlib.sha256(
            f"B7-input-v1|{row['sample_id']}".encode()
        ).digest())
        for row in group[:3]:
            if _sha(row["path"]) != row["expected_sha256"]:
                raise ValueError("N3 selected media SHA mismatch")
            index = cache_index[(row["sample_id"], "original")]
            if n3["rows"][index]["split"] != "train":
                raise ValueError("N3 selected row is not training")
            rgb, pts = decode(row["path"], match_three_fps=True)
            if pts != n3["rows"][index]["pts_seconds"]:
                raise ValueError("N3 selected native PTS differ from cache")
            n3_rows.append({
                "pool": "N3",
                "sample_id": row["sample_id"],
                "cache_index": index,
                "rgb": rgb,
                "reference": n3["residual"][index, :, :5],
                "producer_rgb_sha_available": False,
            })

    selected_current_rows = []
    for role in ("real", "HunyuanVideo", "Wan2.1"):
        group = [
            (index, row) for index, row in enumerate(current["rows"])
            if row["split"] == "train"
            and (row.get("archive_role") or row.get("generator") or "real") == role
        ]
        group.sort(key=lambda pair: hashlib.sha256(
            f"B7-input-v1|{pair[1]['sample_id']}".encode()
        ).digest())
        selected_current_rows.extend((index, row) for index, row in group[:3])
    qualification = {
        row["sample_id"]: row for row in read_jsonl(QUALIFICATION)
        if row.get("eligible")
    }
    current_rows = []
    for index, row in selected_current_rows:
        prepared_matches = []
        for prepared_path in sorted((B4 / "chunks").glob("*/prepared.json")):
            prepared = json.loads(prepared_path.read_text())
            for record in prepared["rows"]:
                if record["sample_id"] == row["sample_id"]:
                    prepared_matches.append(record)
        if len(prepared_matches) != 1:
            raise ValueError("B4 selected row is missing or duplicated in prepared manifests")
        record = prepared_matches[0]
        if record["original_rgb_sha256"] != record["original_rgb_sha256"].lower():
            raise ValueError("invalid B4 prepared RGB SHA spelling")
        detail = audit(qualification[row["sample_id"]])
        if not detail.get("eligible"):
            raise ValueError("selected B4 row failed its frozen qualification")
        if _sha(row["path"]) != row["expected_sha256"]:
            raise ValueError("B4 selected media SHA mismatch")
        rgb = normalize(detail, exact_grid=True)
        if _tensor_sha(rgb) != record["original_rgb_sha256"]:
            raise ValueError("B4 reconstructed RGB SHA differs from prepared RGB")
        current_rows_by_id = current["rows"][index]
        if current_rows_by_id["sample_id"] != row["sample_id"]:
            raise ValueError("B4 selected row/cache index mismatch")
        # The cache identity was already checked against B7's fixed-row replay.
        current_rows.append({
            "pool": "B4",
            "sample_id": row["sample_id"],
            "cache_index": index,
            "rgb": rgb,
            "reference": current["residual"][index, :, :5],
            "producer_rgb_sha_available": True,
        })
    return n3_rows + current_rows


def _measure(rows, thread_count, batch_size, channels_last_3d):
    torch.set_num_threads(thread_count)
    outputs = {}
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        batch = torch.stack([row["rgb"] for row in batch_rows])
        if channels_last_3d:
            batch = batch.contiguous(memory_format=torch.channels_last_3d)
        else:
            batch = batch.contiguous()
        residual = pixel_residual(batch)
        for offset, row in enumerate(batch_rows):
            outputs[row["sample_id"]] = residual[offset]
    details = {}
    for row in rows:
        delta = (row["reference"].double() - outputs[row["sample_id"]].double()).abs()
        details[row["sample_id"]] = float(delta.max())
    return details


def run():
    started = time.monotonic()
    preflight = json.loads((RUN / "pre-run.json").read_text())
    root_bytes_before, free_bytes_before = _resource_guard()
    rows = _selected_rgb()
    if len(rows) != 15 or Counter(row["pool"] for row in rows) != {"N3": 6, "B4": 9}:
        raise ValueError("fixed row count changed")
    reference_rgb_sha = {
        row["sample_id"]: _tensor_sha(row["rgb"])
        for row in rows
    }
    settings = []
    for threads in (1, 2, 4):
        for batch_size in (1, 4, 6, 15):
            for channels_last in (False, True):
                errors = _measure(rows, threads, batch_size, channels_last)
                settings.append({
                    "threads": threads,
                    "batch_size": batch_size,
                    "memory_format": "channels_last_3d" if channels_last else "contiguous",
                    "max_abs_by_pool": {
                        pool: max(
                            errors[row["sample_id"]] for row in rows
                            if row["pool"] == pool
                        )
                        for pool in ("N3", "B4")
                    },
                    "row_max_abs": errors,
                })
    if reference_rgb_sha != {row["sample_id"]: _tensor_sha(row["rgb"]) for row in rows}:
        raise AssertionError("diagnostic mutated frozen RGB inputs")
    result = {
        "run_id": "b8_screen_replay_v1/attempt-07-cpu-diagnostic",
        "source_commit": preflight["source_commit"],
        "pre_run_sha256": _sha(RUN / "pre-run.json"),
        "status": "cpu_only_residual_sensitivity_complete",
        "samples": [
            {
                "pool": row["pool"],
                "sample_id": row["sample_id"],
                "cache_index": row["cache_index"],
                "producer_rgb_sha_available": row["producer_rgb_sha_available"],
                "rgb_sha256": reference_rgb_sha[row["sample_id"]],
            }
            for row in rows
        ],
        "settings": settings,
        "cpu_reference_threshold": 1e-6,
        "gpu_requested": False,
        "detector_scores_computed": False,
        "weights_updated": False,
        "training_started": False,
        "elapsed_seconds": time.monotonic() - started,
        "torch_version": torch.__version__,
        "device": "cpu",
        "b8_root_bytes_before": root_bytes_before,
        "cloud_free_bytes_before": free_bytes_before,
    }
    output = RUN / "cpu-residual-diagnostic.json"
    with output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    root_bytes_after, free_bytes_after = _resource_guard()
    result["b8_root_bytes_after"] = root_bytes_after
    result["cloud_free_bytes_after"] = free_bytes_after
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({
        "status": result["status"],
        "rows": len(rows),
        "settings": len(settings),
        "elapsed_seconds": result["elapsed_seconds"],
    }, sort_keys=True))


if __name__ == "__main__":
    pre_run = _preflight()
    if RUN.exists():
        raise FileExistsError(f"diagnostic run directory exists: {RUN}")
    RUN.mkdir(parents=True, exist_ok=False)
    (RUN / "pre-run.json").write_text(
        json.dumps(pre_run, sort_keys=True, indent=2) + "\n"
    )
    run()
