"""B8 fixed-row production-path replay. Never invokes detector scoring/training."""

import importlib.util
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import sys
import subprocess

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
B8_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1"
RUN = B8_ROOT / "attempt-06"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
N3 = ROOT / "runs/r016_training_20261201/n3"
N3_PRODUCER = ROOT / "runs/r016_training_20261201/code"
N3_FEATURES = N3_PRODUCER / "features.py"
B4_FEATURES = ROOT / "research-code/snn_mast_baseline/features.py"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B4 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1"
B7_SUPPORT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/replay-v2"
TRAINER = B4 / "frozen-trainer"
EXTRACTOR = B4 / "frozen-extractor"
SCALE_WEIGHT = ROOT / "runs/r016_temporal_20261210/independent_long_seed17_v1/scaled/scaled.pt"
XCLIP = ROOT / "cache/xclip-base-patch16-d6184e3"
XCLIP_SHA = "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"
FEATURES_SHA = "5feffed13ea8a1f5505fc25c71488edd74cd95d1962f11d71e62924568c0a641"
B4_VIEWS = B4 / "research-code/snn_mast_baseline/optimization_b/b4_views.py"
B4_VIEWS_SHA = "1c0242f1b12ccbb7dff8cbfa04b94526de36692991f2f7c422ec46e3bcad262e"
B4_CONFIG = B4 / "research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json"
B4_CONFIG_SHA = "131140ff005b8bb8a7f1f6893de21e992f2aba83a8d6a30a81022d19a5957089"
N3_MANIFEST = N3 / "manifest.jsonl"
N3_MANIFEST_SHA = "0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838"
N3_CACHE_SHA = "5b0998a8dacd7fde618fb72d9472c2b85dbb3aed9dd35c8c913af2c9f9ff06d9"
CURRENT_CACHE_SHA = "bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7"
QUALIFICATION_SHA = "2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622"
sys.path.insert(0, str(B7_SUPPORT))
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
sys.path.insert(0, str(N3_PRODUCER))
sys.path.insert(0, str(B4 / "research-code/snn_mast_baseline/optimization_b"))
from b8_screen_core import n3_production_batch_starts


def file_sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_feature_module(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load producer module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(reference, replay):
    reference_meta = {
        "shape": list(reference.shape),
        "dtype": str(reference.dtype),
        "device": str(reference.device),
        "stride": list(reference.stride()),
    }
    replay_meta = {
        "shape": list(replay.shape),
        "dtype": str(replay.dtype),
        "device": str(replay.device),
        "stride": list(replay.stride()),
    }
    ref = reference.detach().cpu().double().numpy()
    got = replay.detach().cpu().double().numpy()
    delta = np.abs(ref - got)
    axes = tuple(range(1, delta.ndim))
    per_row_max = delta.max(axis=axes)
    left = ref.reshape(len(ref), -1)
    right = got.reshape(len(got), -1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    numerator = np.sum(left * right, axis=1)
    cosine = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator > 1e-30)
    return {"max_abs": float(delta.max()), "min_cosine": float(cosine.min()),
            "per_row_max_abs": per_row_max.tolist(),
            "reference_tensor": reference_meta,
            "replay_tensor": replay_meta}


def deterministic_rows():
    manifest = [json.loads(line) for line in (N3 / "manifest.jsonl").open()]
    n3 = torch.load(N3 / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    cache_row = {(row["sample_id"], row.get("condition", "original")): index
                 for index, row in enumerate(n3["rows"])}
    n3_selected = []
    for role in ("kinetics400", "pika"):
        group = [row for row in manifest if row["split"] == "train"
                 and (row.get("real_source") or row.get("generator")) == role]
        group.sort(key=lambda row: hashlib.sha256(
            f"B7-input-v1|{row['sample_id']}".encode()).digest())
        for row in group[:3]:
            n3_selected.append({**row, "cache_index": cache_row[(row["sample_id"], "original")]})
    current = torch.load(CURRENT, map_location="cpu", weights_only=True, mmap=True)
    current_selected = []
    for role in ("real", "HunyuanVideo", "Wan2.1"):
        group = [(index, row) for index, row in enumerate(current["rows"])
                 if row["split"] == "train"
                 and (row.get("archive_role") or row.get("generator") or "real") == role]
        group.sort(key=lambda pair: hashlib.sha256(
            f"B7-input-v1|{pair[1]['sample_id']}".encode()).digest())
        current_selected.extend({**row, "cache_index": index} for index, row in group[:3])
    return n3_selected, n3, current_selected, current


def find_prepared_rows():
    found = {}
    for path in sorted((B4 / "chunks").glob("*/prepared.json")):
        prepared = json.loads(path.read_text())
        number = int(path.parent.name)
        group_order = list(dict.fromkeys(row["ancestor_id"] for row in prepared["rows"]))
        group_positions = {ancestor: index for index, ancestor in enumerate(group_order)}
        for row in prepared["rows"]:
            if row["sample_id"] in found:
                raise ValueError(f"duplicate prepared row: {row['sample_id']}")
            found[row["sample_id"]] = {
                "row": row,
                "chunk": number,
                "group_position": group_positions[row["ancestor_id"]],
            }
    return found


def run_cuda():
    if file_sha(PUBLIC) != PUBLIC_SHA:
        raise ValueError("Public GPU helper SHA mismatch")
    command = [sys.executable, str(PUBLIC), "gpu-exec", "--", sys.executable,
               __file__, "--locked"]
    subprocess.run(command, check=True)


def replay():
    from audit_native_windows import audit
    from cache_native_pairs import normalize

    if file_sha(PUBLIC) != PUBLIC_SHA:
        raise ValueError("Public GPU helper SHA mismatch")
    frozen_sources = {
        "N3_manifest": (N3_MANIFEST, N3_MANIFEST_SHA),
        "N3_cache": (N3 / "features.pt", N3_CACHE_SHA),
        "B4_cache": (CURRENT, CURRENT_CACHE_SHA),
        "B4_qualification": (QUALIFICATION, QUALIFICATION_SHA),
        "B4_config": (B4_CONFIG, B4_CONFIG_SHA),
        "N3_features": (N3_FEATURES, FEATURES_SHA),
        "B4_features": (B4_FEATURES, FEATURES_SHA),
        "B4_views": (B4_VIEWS, B4_VIEWS_SHA),
        "XCLIP_weights": (XCLIP / "model.safetensors", XCLIP_SHA),
    }
    for name, (path, expected) in frozen_sources.items():
        actual = file_sha(path)
        if actual != expected:
            raise ValueError(f"{name} frozen source SHA mismatch: {actual}")
    torch.set_num_threads(2)
    n3_features = load_feature_module(N3_FEATURES, "b8_n3_producer_features")
    b4_features = load_feature_module(B4_FEATURES, "b8_b4_producer_features")
    n3_rows, n3, b4_rows, b4 = deterministic_rows()
    if n3["source"].get("weight_sha256") != XCLIP_SHA:
        raise ValueError("N3 cache X-CLIP weights differ from the frozen source")
    if b4["source"].get("xclip_weight_sha256") != XCLIP_SHA:
        raise ValueError("B4 cache X-CLIP weights differ from the frozen source")
    n3_manifest = {row["sample_id"]: row for row in
                   (json.loads(line) for line in (N3 / "manifest.jsonl").open())}
    for row in n3_rows:
        manifest_row = n3_manifest[row["sample_id"]]
        cache_row = n3["rows"][row["cache_index"]]
        identity_fields = (
            "sample_id", "ancestor_id", "split", "label", "expected_sha256",
            "real_source", "generator",
        )
        for key in identity_fields:
            manifest_value = manifest_row.get(key)
            cache_value = cache_row.get(key)
            if manifest_value != cache_value:
                raise ValueError(f"N3 manifest/cache identity mismatch: {row['sample_id']} {key}")
    qualification = {
        row["sample_id"]: row for row in
        (json.loads(line) for line in QUALIFICATION.open()) if row.get("eligible")
    }
    prepared = find_prepared_rows()
    selected_b4_ids = {row["sample_id"] for row in b4_rows}
    b4_rows.sort(key=lambda row: (row["ancestor_id"],
                                  row.get("archive_role") or row.get("generator") or "real"))

    rgb_values, evidence = {}, {}
    for row in n3_rows:
        if file_sha(row["path"]) != row["expected_sha256"]:
            raise ValueError(f"N3 media SHA changed: {row['sample_id']}")
        rgb, pts = n3_features.decode(row["path"], match_three_fps=True)
        if pts != n3["rows"][row["cache_index"]]["pts_seconds"] or len(set(pts)) != 4:
            raise ValueError(f"N3 PTS/repeat map mismatch: {row['sample_id']}")
        seen_pts = set()
        repeat_positions = []
        for position, point in enumerate(pts):
            if point in seen_pts:
                repeat_positions.append(position)
            seen_pts.add(point)
        rgb_values[row["sample_id"]] = rgb
        evidence[row["sample_id"]] = {"pool": "N3", "cache_index": row["cache_index"],
                                      "role": row["real_source"] or row["generator"], "pts": pts,
                                      "repeat_positions": repeat_positions}

    for row in b4_rows:
        sid = row["sample_id"]
        qualified = qualification[sid]
        item = prepared[sid]
        record, chunk_number, position = item["row"], item["chunk"], item["group_position"]
        if file_sha(row["path"]) != row["expected_sha256"]:
            raise ValueError(f"B4 media SHA changed: {sid}")
        if (record["row"] != row["cache_index"] or record["media_sha256"] != row["expected_sha256"]
                or record["native_pts"] != row["dense_pts"] or qualified["dense_pts"] != row["dense_pts"]
                or record["split"] != row["split"] or record["label"] != row["label"]):
            raise ValueError(f"B4 prepared/cache join mismatch: {sid}")
        for field in ("dense_ordinals", "sparse_repeat_map"):
            if qualified[field] != row[field]:
                raise ValueError(f"B4 PTS/repeat mapping mismatch: {sid} {field}")
        if qualified["window_start_pts"] != record["window_start_pts"]:
            raise ValueError(f"B4 native window start mismatch: {sid}")
        if chunk_number == 0:
            producer_rgb_path = B4 / "chunks/0000/rgb.pt"
            if not producer_rgb_path.is_file():
                raise ValueError("B4 chunk 0000 original RGB producer artifact missing")
            stored = torch.load(producer_rgb_path, map_location="cpu", weights_only=True, mmap=True)
            prepared_chunk = json.loads((producer_rgb_path.parent / "prepared.json").read_text())
            ancestor_order = list(dict.fromkeys(
                entry["ancestor_id"] for entry in prepared_chunk["rows"]))
            if row["ancestor_id"] not in ancestor_order:
                raise ValueError(f"B4 selected ancestor absent from chunk 0000: {sid}")
            group_index = ancestor_order.index(row["ancestor_id"])
            group_records = [entry for entry in prepared_chunk["rows"]
                             if entry["ancestor_id"] == row["ancestor_id"]]
            role_order = [entry["role"] for entry in group_records]
            role_index = role_order.index(row.get("archive_role") or row.get("generator") or "real")
            group = stored[group_index]
            original_rgb = group[2 * role_index + 1]
            if tensor_sha(original_rgb) != record["original_rgb_sha256"]:
                raise ValueError(f"B4 chunk-0000 stored RGB hash mismatch: {sid}")
        rgb = normalize(qualified, exact_grid=True)
        normalized_sha = tensor_sha(rgb)
        if normalized_sha != record["original_rgb_sha256"]:
            raise ValueError(f"B4 normalized RGB hash mismatch: {sid}")
        rgb_values[sid] = rgb
        evidence[sid] = {"pool": "B4", "cache_index": row["cache_index"],
                         "role": row.get("archive_role") or row.get("generator") or "real",
                         "prepared_chunk": chunk_number, "prepared_group_position": position,
                         "rgb_sha_matches_prepared": True,
                         "dense_ordinals": row["dense_ordinals"],
                         "sparse_repeat_map": row["sparse_repeat_map"],
                         "pts": [str(Fraction(value) * Fraction(qualified["stream"]["time_base"]))
                                 for value in row["dense_pts"]]}

    n3_items = list(n3_rows)
    n3_original_indices = [row["cache_index"] for row in n3_items]
    n3_rgb = torch.stack([rgb_values[row["sample_id"]] for row in n3_items])
    n3_cpu_pixels = n3_features.pixel_residual(n3_rgb)

    b4_rgb = [rgb_values[row["sample_id"]] for row in b4_rows]
    b4_cpu_pixels = [b4_features.pixel_residual(value.unsqueeze(0))[0] for value in b4_rgb]

    backbone = n3_features.load_backbone(XCLIP, "cuda")
    torch.cuda.reset_peak_memory_stats()
    n3_results = []
    n3_batch_contracts = []
    n3_selected_by_index = {row["cache_index"]: row for row in n3_items}
    n3_cache_rows = n3["rows"]
    n3_batch_starts = n3_production_batch_starts(n3_selected_by_index, 4)
    n3_rgb_by_index = {row["cache_index"]: rgb for row, rgb in zip(n3_items, n3_rgb, strict=True)}
    n3_result_by_id = {}
    for batch_start in n3_batch_starts:
        batch_end = min(batch_start + 4, len(n3_cache_rows))
        batch_rows = []
        batch_rgb = []
        for cache_index in range(batch_start, batch_end):
            row = n3_cache_rows[cache_index]
            if row["split"] != "train" or row.get("condition", "original") != "original":
                raise ValueError(
                    f"N3 production batch would require a non-training row: {cache_index}"
                )
            if cache_index in n3_selected_by_index:
                selected_row = n3_selected_by_index[cache_index]
                if selected_row["sample_id"] != row["sample_id"]:
                    raise ValueError("N3 selected cache index/sample identity mismatch")
            if cache_index not in n3_rgb_by_index:
                if file_sha(row["path"]) != row["expected_sha256"]:
                    raise ValueError(f"N3 batch peer media SHA changed: {row['sample_id']}")
                peer_rgb, peer_pts = n3_features.decode(row["path"], match_three_fps=True)
                if peer_pts != row["pts_seconds"] or len(set(peer_pts)) != 4:
                    raise ValueError(f"N3 batch peer PTS/repeat map mismatch: {row['sample_id']}")
                n3_rgb_by_index[cache_index] = peer_rgb
            batch_rows.append(row)
            batch_rgb.append(n3_rgb_by_index[cache_index])
        cpu_batch = torch.stack(batch_rgb)
        n3_batch_contracts.append({
            "cache_batch_start": batch_start,
            "cache_indices": list(range(batch_start, batch_end)),
            "sample_ids": [row["sample_id"] for row in batch_rows],
            "splits": [row["split"] for row in batch_rows],
            "selected_rows": [
                row["sample_id"] for cache_index, row in
                zip(range(batch_start, batch_end), batch_rows, strict=True)
                if cache_index in n3_selected_by_index
            ],
            "shape": list(cpu_batch.shape),
            "dtype": str(cpu_batch.dtype),
            "stride": list(cpu_batch.stride()),
            "contiguous": cpu_batch.is_contiguous(),
            "channels_last": cpu_batch.is_contiguous(memory_format=torch.channels_last),
        })
        frames = cpu_batch.cuda()
        with torch.inference_mode():
            got = n3_features.encode(backbone, frames)
        for position, row in enumerate(batch_rows):
            cache_index = batch_start + position
            if cache_index in n3_selected_by_index:
                n3_result_by_id[row["sample_id"]] = {
                    key: value[position:position + 1] for key, value in got.items()
                }
    n3_results = [
        (row["cache_index"], n3_result_by_id[row["sample_id"]])
        for row in n3_items
    ]
    del backbone
    torch.cuda.empty_cache()
    backbone = b4_features.load_backbone(XCLIP, "cuda")

    b4_results = {}
    b4_batch_contracts = []
    prepared_records = {item["row"]["sample_id"]: item["row"] for item in prepared.values()}
    selected_ancestors = {row["ancestor_id"] for row in b4_rows}
    all_b4_rows = {row["sample_id"]: row for row in b4["rows"]}
    for ancestor in sorted(selected_ancestors):
        group = [all_b4_rows[sample_id] for sample_id, record in prepared_records.items()
                 if record["ancestor_id"] == ancestor]
        group.sort(key=lambda row: row.get("archive_role") or row.get("generator") or "real")
        if len(group) != 3 or {row.get("archive_role") or row.get("generator") or "real"
                               for row in group} != {"real", "HunyuanVideo", "Wan2.1"}:
            raise ValueError(f"B4 producer ancestor group is incomplete: {ancestor}")
        dense = []
        for row in group:
            sid = row["sample_id"]
            if sid not in rgb_values:
                qualified = qualification[sid]
                from audit_native_windows import audit as audit_b4
                from cache_native_pairs import normalize
                live = audit_b4(qualified)
                if not live.get("eligible") or live["dense_pts"] != row["dense_pts"]:
                    raise ValueError(f"B4 producer counterpart audit failed: {sid}")
                rgb_values[sid] = normalize(qualified, exact_grid=True)
            dense.append(rgb_values[sid])
        sparse = [frames[row["sparse_repeat_map"]] for frames, row in zip(dense, group, strict=True)]
        cpu_batch = torch.stack([clip for pair in zip(dense, sparse, strict=True) for clip in pair])
        b4_batch_contracts.append({
            "ancestor_id": ancestor,
            "roles": [row.get("archive_role") or row.get("generator") or "real" for row in group],
            "sample_ids": [row["sample_id"] for row in group],
            "interleaving": [value for _ in group for value in ("dense", "sparse")],
            "shape": list(cpu_batch.shape),
            "dtype": str(cpu_batch.dtype),
            "stride": list(cpu_batch.stride()),
            "contiguous": cpu_batch.is_contiguous(),
            "channels_last": cpu_batch.is_contiguous(memory_format=torch.channels_last),
        })
        batch = cpu_batch.cuda()
        with torch.inference_mode():
            output = b4_features.encode(backbone, batch)
        for key, value in output.items():
            output[key] = value.cpu()[::2].contiguous()
        for position, row in enumerate(group):
            if row["sample_id"] in selected_b4_ids:
                b4_results[row["sample_id"]] = {
                    key: value[position:position + 1] for key, value in output.items()
                }

    component_report = {"N3": {}, "B4": {}}
    for pool, items, cache in (
        ("N3", [(row, got) for row, (_, got) in zip(n3_items, n3_results, strict=True)], n3),
        ("B4", [(row, b4_results[row["sample_id"]]) for row in b4_rows], b4),
    ):
        per_name = {}
        for name in ("residual", "video", "trajectory"):
            refs, replays = [], []
            for row, result in items:
                refs.append(cache[name][row["cache_index"]].unsqueeze(0))
                replays.append(result[name].detach().cpu())
            reference = torch.cat(refs)
            replayed = torch.cat(replays)
            if name == "residual":
                per_name["five_pixel_channels_cuda"] = compare(reference[:, :, :5], replayed[:, :, :5])
                per_name["two_local_trajectory_maps"] = compare(reference[:, :, 5:7], replayed[:, :, 5:7])
            else:
                per_name[name] = compare(reference, replayed)
        component_report[pool] = per_name

    n3_cpu_rows = []
    for row, pixels in zip(n3_items, n3_cpu_pixels, strict=True):
        idx = row["cache_index"]
        n3_cpu_rows.append((row, pixels,
                            compare(n3["residual"][idx:idx+1, :, :5], pixels.unsqueeze(0))))
    b4_cpu_rows = []
    for row, pixels in zip(b4_rows, b4_cpu_pixels, strict=True):
        idx = row["cache_index"]
        b4_cpu_rows.append((row, pixels,
                            compare(b4["residual"][idx:idx+1, :, :5], pixels.unsqueeze(0))))

    cuda_pixels = {
        "N3": {row["sample_id"]: result["residual"][:, :, :5] for row, result in
               [(row, got) for row, (_, got) in zip(n3_items, n3_results, strict=True)]},
        "B4": {sid: result["residual"][:, :, :5] for sid, result in b4_results.items()},
    }
    same_rgb_cross_device = {"N3": [], "B4": []}
    for row, cpu_pixels, _ in n3_cpu_rows:
        sid = row["sample_id"]
        same_rgb_cross_device["N3"].append(compare(cpu_pixels.unsqueeze(0), cuda_pixels["N3"][sid].detach().cpu()))
    for row, cpu_pixels, _ in b4_cpu_rows:
        sid = row["sample_id"]
        same_rgb_cross_device["B4"].append(compare(cpu_pixels.unsqueeze(0), cuda_pixels["B4"][sid].detach().cpu()))

    wrong_row_shift = float(torch.max(torch.abs(
        n3["residual"][n3_original_indices[:-1]] - n3["residual"][n3_original_indices[1:]])))
    swapped_channels = float(torch.max(torch.abs(
        n3["residual"][n3_original_indices] -
        n3["residual"][n3_original_indices][:, :, [1, 0, 2, 3, 4, 5, 6]])))
    if wrong_row_shift <= 1e-6 or swapped_channels <= 1e-6:
        raise ValueError("Replay negative control failed")

    result = {
        "status": "replayed",
        "samples": [evidence[row["sample_id"]] | {"sample_id": row["sample_id"]}
                    for row in n3_items + b4_rows],
        "n3_cpu_pixel_rows": [{"sample_id": row["sample_id"], **diff}
                              for row, _, diff in n3_cpu_rows],
        "b4_cpu_pixel_rows": [{"sample_id": row["sample_id"], **diff}
                              for row, _, diff in b4_cpu_rows],
        "rgb_identity": {
            "B4": {
                "rows_checked": len(b4_rows),
                "rows_matching_prepared_rgb_sha256": sum(
                    evidence[row["sample_id"]]["rgb_sha_matches_prepared"]
                    for row in b4_rows
                ),
                "max_abs_when_hash_matches": 0.0 if all(
                    evidence[row["sample_id"]]["rgb_sha_matches_prepared"]
                    for row in b4_rows
                ) else None,
            },
            "N3": {
                "rows_checked": len(n3_rows),
                "original_rgb_hash_available": False,
                "verification": "source SHA and native PTS verified; no original RGB artifact/hash in frozen N3 cache",
            },
        },
        "feature_components": component_report,
        "production_batch_contracts": {
            "N3_cache_batch_size": 4,
            "N3_cache_batch_peer_policy": (
                "replay the exact row-index batch for selected rows; all peers verified train/original only"
            ),
            "N3_batches": n3_batch_contracts,
            "B4_chunk_batch_size": 6,
            "B4_batches": b4_batch_contracts,
            "B4_role_order": "sorted archive_role",
            "B4_sparse_repeat_map": "row.sparse_repeat_map",
        },
        "same_rgb_cpu_vs_cuda_pixel": same_rgb_cross_device,
        "negative_controls": {"one_row_shift_max_abs": wrong_row_shift,
                              "swap_two_channels_max_abs": swapped_channels},
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(),
        "source_hashes": {
            "N3_features": file_sha(N3_FEATURES),
            "B4_features": file_sha(B4_FEATURES),
            "B4_views": file_sha(B4 / "research-code/snn_mast_baseline/optimization_b/b4_views.py"),
            "public_helper": file_sha(PUBLIC),
        },
        "detector_scores_computed": False,
        "weights_updated": False,
        "training_started": False,
    }
    thresholds = {"b4_rgb_max_abs": 1e-6, "cpu_pixel_max_abs": 1e-6,
                  "cuda_feature_max_abs": 1e-4, "cuda_feature_min_cosine": .99999}
    cpu_maxima = {
        "N3": max(item["max_abs"] for item in result["n3_cpu_pixel_rows"]),
        "B4": max(item["max_abs"] for item in result["b4_cpu_pixel_rows"]),
    }
    cuda_metrics = [metrics for pool_metrics in component_report.values()
                    for metrics in pool_metrics.values()]
    result["thresholds"] = thresholds
    result["cpu_pixel_max_abs_by_pool"] = cpu_maxima
    result["cuda_feature_max_abs"] = max(item["max_abs"] for item in cuda_metrics)
    result["cuda_feature_min_cosine"] = min(item["min_cosine"] for item in cuda_metrics)
    result["five_pixel_channels_cuda_identity"] = {}
    channel_names = ("laplace", "edge", "chroma", "frame_difference", "second_difference")
    for pool, items, cache, replay_by_id in (
        (
            "N3",
            n3_items,
            n3,
            {row["sample_id"]: got for row, (_, got) in zip(n3_items, n3_results, strict=True)},
        ),
        ("B4", b4_rows, b4, b4_results),
    ):
        report = {"per_channel_bitwise_equal_counts": {}, "per_channel_max_abs": {}}
        for channel, channel_name in enumerate(channel_names):
            comparisons = []
            for row in items:
                idx = row["cache_index"]
                cached = cache["residual"][idx, :, channel].detach().cpu()
                replayed = replay_by_id[row["sample_id"]]["residual"][0, :, channel].detach().cpu()
                comparisons.append({
                    "bitwise_equal": torch.equal(cached, replayed),
                    "max_abs": float((cached - replayed).abs().max()),
                })
            report["per_channel_bitwise_equal_counts"][channel_name] = sum(
                item["bitwise_equal"] for item in comparisons
            )
            report["per_channel_max_abs"][channel_name] = max(
                item["max_abs"] for item in comparisons
            )
        result["five_pixel_channels_cuda_identity"][pool] = report
    result["input_replay_pass"] = (
        result["rgb_identity"]["B4"]["rows_matching_prepared_rgb_sha256"] == len(b4_rows)
        and max(cpu_maxima.values()) <= thresholds["cpu_pixel_max_abs"]
        and result["cuda_feature_max_abs"] <= thresholds["cuda_feature_max_abs"]
        and result["cuda_feature_min_cosine"] >= thresholds["cuda_feature_min_cosine"]
    )
    (RUN / "input-replay.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "ok", "samples": len(result["samples"]),
                      "gpu_features": 15, "detector_scores_computed": False}))


if __name__ == "__main__":
    if "--locked" in sys.argv:
        RUN.mkdir(parents=True, exist_ok=True)
        replay()
    else:
        run_cuda()
