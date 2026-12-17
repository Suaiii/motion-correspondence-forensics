"""B8 score-blind pilot retrieval and control audit; never scores detectors."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import av
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
RUN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1"
N3 = ROOT / "runs/r016_training_20261201/n3"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B7 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b8_screen_core import first_window_hits, frame_hashes, phash64, strict_increasing_triple


def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def read_jsonl(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def lineage_tokens(row):
    tokens = set()
    for key in ("sample_id", "ancestor_id", "source_video_id", "video_id",
                "dataset_member", "official_member", "path"):
        value = row.get(key)
        if not value:
            continue
        text = str(value)
        if key == "path":
            text = Path(text).name
        tokens.add(text)
        tokens.add(text.rsplit(".", 1)[0])
        tokens.update(re.findall(r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])", text))
    return sorted(token.removeprefix("youtube:") for token in tokens if token)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def guard_resources():
    usage = __import__("shutil").disk_usage(RUN)
    if usage.free < 40 * (1 << 30):
        raise RuntimeError(f"Cloud free-space stop line reached: {usage.free}")
    total = sum(path.stat().st_size for path in RUN.rglob("*") if path.is_file())
    if total > (1 << 30):
        raise RuntimeError(f"B8 run directory exceeded 1 GiB: {total}")
    return usage.free, total


def select_rows(n3, current):
    n3_rows = []
    for role in ("kinetics400", "pika"):
        group = [row for row in n3["rows"] if row["split"] == "train"
                 and row.get("condition", "original") == "original"
                 and (row.get("real_source") or row.get("generator")) == role]
        group.sort(key=lambda row: hashlib.sha256(
            f"B8-positive-v1|{row['sample_id']}".encode()).digest())
        n3_rows.extend(group[:12])
    current_roles = {}
    for role in ("real", "HunyuanVideo", "Wan2.1"):
        indices = [(index, row) for index, row in enumerate(current["rows"])
                   if row["split"] in ("train", "calibration", "development_test")
                   and (row.get("archive_role") or row.get("generator") or "real") == role]
        indices.sort(key=lambda pair: hashlib.sha256(
            f"B8-pilot-decoy-v1|{pair[1]['sample_id']}".encode()).digest())
        current_roles[role] = indices
    decoys = []
    for split, count in (("train", 32), ("calibration", 32), ("development_test", 32)):
        group = [(index, row) for role_rows in current_roles.values() for index, row in role_rows
                 if row["split"] == split]
        group.sort(key=lambda pair: hashlib.sha256(
            f"B8-pilot-decoy-v1|{split}|{pair[1]['sample_id']}".encode()).digest())
        decoys.extend((index, row) for index, row in group[:count])
    return n3_rows, decoys


def decode_target_frames(row, sample_times, *, match_three_fps=False):
    requested = sorted(set(float(value) for value in sample_times))
    chosen = {}
    failures = []
    with av.open(row["path"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        origin = None
        pending = 0
        last = None
        seen_pts = set()
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            seconds = float(pts - origin)
            if last is not None and seconds <= last:
                failures.append("non_monotone_pts")
                break
            last = seconds
            while pending < len(requested) and seconds >= requested[pending]:
                if pts not in seen_pts:
                    rgb = frame.to_ndarray(format="rgb24")
                    chosen[pending] = (pts, rgb)
                    seen_pts.add(pts)
                else:
                    failures.append(f"duplicate_pts_target_{pending}")
                pending += 1
            if pending == len(requested):
                break
    frames = []
    pts_out = []
    for index in range(len(requested)):
        if index not in chosen:
            failures.append(f"uncovered_target_{index}")
            continue
        pts, rgb = chosen[index]
        pts_out.append(str(pts))
        frames.append(rgb)
    return requested, pts_out, frames, failures


def signature_for_times(row, times):
    requested, pts, frames, failures = decode_target_frames(row, times)
    signatures = [frame_hashes(rgb) for rgb in frames]
    hashes = np.asarray(signatures, dtype="<u8")
    relative = np.asarray([float(value) for value in pts], dtype=np.float64)
    return requested, relative, hashes, failures


def multitime_signature(row):
    from PIL import Image

    fixed = (0., 1/3, 2/3, 1., 2., 3., 4., 6., 8., 12., 16., 24., 32.)
    timestamps, signatures, failures = [], [], []
    with av.open(row["path"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration / av.time_base)
        else:
            raise ValueError("missing usable video duration")
        requested = sorted(set([value for value in fixed if value < duration] +
                               [duration * fraction for fraction in (.1, .3, .5, .7, .9)]))
        cursor, origin, previous = 0, None, None
        seen_pts = set()
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            relative = float(pts - origin)
            if previous is not None and relative <= previous:
                failures.append("non_monotone_pts")
                break
            while cursor < len(requested) and relative >= requested[cursor]:
                target = requested[cursor]
                if previous is None or relative == target:
                    selected_relative, selected_pts, selected_frame = relative, pts, frame
                else:
                    previous_relative, previous_pts, previous_frame = previous
                    if target - previous_relative <= relative - target:
                        selected_relative, selected_pts, selected_frame = (
                            previous_relative, previous_pts, previous_frame)
                    else:
                        selected_relative, selected_pts, selected_frame = relative, pts, frame
                if selected_pts in seen_pts:
                    failures.append(f"duplicate_pts_target_{cursor}")
                else:
                    rgb = selected_frame.to_ndarray(format="rgb24")
                    image = Image.fromarray(rgb).convert("RGB").resize((160, 96), Image.Resampling.LANCZOS)
                    gray = np.asarray(image.convert("L"))
                    timestamps.append(selected_relative)
                    signatures.append((phash64(gray), phash64(gray[10:86, 16:144])))
                    seen_pts.add(selected_pts)
                cursor += 1
            if cursor == len(requested):
                break
            previous = (relative, pts, frame)
    if len(timestamps) < 3:
        failures.append("fewer_than_three_distinct_pts")
    return np.asarray(timestamps, dtype=np.float64), np.asarray(signatures, dtype="<u8"), failures


def n3_signature(row, *, use_cached_pts=True):
    if use_cached_pts:
        selected_pts = list(dict.fromkeys(Fraction(value) for value in row["pts_seconds"]))[:4]
    else:
        from features import decode

        _, mapped = decode(row["path"], match_three_fps=True, timestamps_only=True)
        selected_pts = list(dict.fromkeys(Fraction(value) for value in mapped))[:4]
    pts = selected_pts
    if len(pts) != 4:
        raise ValueError(f"N3 cached mapping does not contain four distinct PTS: {row['sample_id']}")
    frames_by_pts = {}
    with av.open(row["path"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            timestamp = frame.pts * frame.time_base
            if timestamp in pts:
                frames_by_pts[timestamp] = frame.to_ndarray(format="rgb24")
            if len(frames_by_pts) == len(pts):
                break
    if set(frames_by_pts) != set(pts):
        raise ValueError(f"N3 native PTS could not be reproduced: {row['sample_id']}")
    return [str(value) for value in pts], np.asarray(
        [frame_hashes(frames_by_pts[value]) for value in pts], dtype="<u8")


def b4_signature(row):
    support = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/replay-v2"
    sys.path.insert(0, str(support))
    sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
    from audit_native_windows import audit
    live = audit(row)
    if not live.get("eligible"):
        raise ValueError(f"B4 native audit failed: {live.get('reason')}")
    selected_pts = dict(zip(live["dense_ordinals"][:4], live["dense_pts"][:4], strict=True))
    selected = set(selected_pts)
    frames_by_ordinal = {}
    with av.open(live["path"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for ordinal, frame in enumerate(container.decode(stream)):
            if ordinal in selected:
                expected = Fraction(selected_pts[ordinal]) * Fraction(live["stream"]["time_base"])
                actual = Fraction(frame.pts) * frame.time_base
                if actual != expected:
                    raise ValueError("B4 native first-window PTS mismatch")
                frames_by_ordinal[ordinal] = frame.to_ndarray(format="rgb24")
            if ordinal >= max(selected):
                break
    if set(frames_by_ordinal) != selected:
        raise ValueError(f"B4 native first-window frame missing: {row['sample_id']}")
    frames = [frames_by_ordinal[index] for index in sorted(selected)]
    pts = [str(Fraction(selected_pts[index]) * Fraction(live["stream"]["time_base"]))
           for index in sorted(selected)]
    return pts, np.asarray([frame_hashes(frame) for frame in frames], dtype="<u8")


def make_variant(source, destination, offset_seconds, crf):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset_seconds),
        "-i", str(source), "-an", "-vf", "scale=160:96:flags=lanczos",
        "-frames:v", "48", "-c:v", "libx264", "-crf", str(crf),
        "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-y", str(destination),
    ]
    subprocess.run(command, capture_output=True, check=True, timeout=120)


def contact_sheet(left_path, right_path, destination, title):
    from PIL import Image, ImageDraw

    tiles = []
    for path in (left_path, right_path):
        requested, pts, frames, failures = decode_target_frames(
            {"path": str(path)}, [0.0, 1 / 3, 2 / 3, 1.0])
        if failures or len(frames) != 4:
            raise ValueError(f"could not render blind review sheet for {path}: {failures}")
        for frame in frames:
            image = Image.fromarray(frame).convert("RGB").resize((160, 90), Image.Resampling.LANCZOS)
            tiles.append(image)
    canvas = Image.new("RGB", (640, 198), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), title[:110], fill="white")
    for index, tile in enumerate(tiles):
        canvas.paste(tile, ((index % 4) * 160, 18 + (index // 4) * 90))
    canvas.save(destination, format="JPEG", quality=84, optimize=True)
    return sha(destination)


def wilson(successes, count):
    if count <= 0:
        return None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * ((p * (1-p) / count + z * z / (4 * count * count)) ** .5) / denominator
    return [max(0., center-radius), min(1., center+radius)]


def query_cluster_interval(rows, seed, draws=4000):
    groups = {}
    for row in rows:
        groups.setdefault(row["left_ancestor"], []).append(int(row["multi_time_detected"]))
    if not groups:
        return None, 0
    ids = sorted(groups)
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        selected = rng.integers(0, len(ids), size=len(ids))
        values = [value for index in selected for value in groups[ids[index]]]
        estimates[draw] = float(np.mean(values))
    return [float(value) for value in np.quantile(estimates, [.025, .975])], len(ids)


def b7_regression_audit():
    signature_file = B7 / "attempt-2/multitime-signatures.jsonl"
    saved = json.loads((B7 / "replay-v2/screen-controls.json").read_text())
    signatures = {}
    with signature_file.open() as source:
        for line in source:
            record = json.loads(line)
            if not record.get("error"):
                signatures[record["key"]] = (
                    np.asarray(record["pts"], dtype=np.float64),
                    np.asarray(record["hashes"], dtype="<u8"),
                )
    positives = []
    for item in saved["known_positive_controls"]:
        left, right = (signatures[f"B4/{item['samples'][0]}"],
                       signatures[f"B4/{item['samples'][1]}"])
        first = first_window_hits(left[1][:4], right[1][:4])
        multi = strict_increasing_triple(left[0], right[0], left[1][:, [0, 2]], right[1][:, [0, 2]])
        positives.append({"pair": item["candidate_number"],
                          "first_window_detected": first["detected"],
                          "multitime_detected": multi["detected"]})
    negatives = []
    for item in saved["negative_control_pairs"]:
        left, right = (signatures[f"N3/{item['n3_sample']}"],
                       signatures[f"B4/{item['current_sample']}"])
        first = first_window_hits(left[1][:4], right[1][:4])
        multi = strict_increasing_triple(left[0], right[0], left[1][:, [0, 2]], right[1][:, [0, 2]])
        negatives.append({"n3_sample": item["n3_sample"], "current_sample": item["current_sample"],
                          "first_window_detected": first["detected"],
                          "multitime_detected": multi["detected"]})
    return {
        "status": "historical_regression_only",
        "positive_n": len(positives),
        "positive_first_window_detected": sum(item["first_window_detected"] for item in positives),
        "positive_multitime_detected": sum(item["multitime_detected"] for item in positives),
        "negative_n": len(negatives),
        "negative_first_window_flagged": sum(item["first_window_detected"] for item in negatives),
        "negative_multitime_flagged": sum(item["multitime_detected"] for item in negatives),
        "positives": positives,
        "negatives": negatives,
        "used_as_new_independent_controls": False,
    }


def pilot():
    started = time.monotonic()
    free_before, run_bytes_before = guard_resources()
    n3 = torch.load(N3 / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    current = torch.load(CURRENT, map_location="cpu", weights_only=True, mmap=True)
    n3_rows, decoys = select_rows(n3, current)
    assert len(n3_rows) == 24 and len(decoys) == 96
    qualifications = {row["sample_id"]: row for row in read_jsonl(QUALIFICATION)
                      if row.get("eligible")}
    old_screen = json.loads((B7 / "replay-v2/screen-controls.json").read_text())
    failed_row_ids = old_screen.get("missing_current_signatures", [])
    failure_recheck = []
    current_by_id = {row["sample_id"]: row for row in current["rows"]}
    for sample_id in failed_row_ids:
        row = current_by_id[sample_id]
        result = {"sample_id": sample_id, "split": row["split"], "role": row.get("archive_role"),
                  "expected_sha256": row["expected_sha256"], "media_sha256_matches": False,
                  "b4_first_window_redecoded": False, "b4_multitime_redecoded": False,
                  "failure": None}
        try:
            result["media_sha256_matches"] = sha(Path(row["path"])) == row["expected_sha256"]
            if not result["media_sha256_matches"]:
                raise ValueError("media SHA differs from frozen cache")
            qualified = qualifications[sample_id]
            b4_signature(qualified)
            result["b4_first_window_redecoded"] = True
            _, multi_hashes, failures = multitime_signature(qualified)
            result["b4_multitime_redecoded"] = len(multi_hashes) >= 3 and not failures
            result["decode_failures"] = failures
        except Exception as error:
            result["failure"] = repr(error)
        failure_recheck.append(result)
    query_records, decoy_records, positives, failures = [], [], [], []
    temp_root = RUN / "pilot-media"
    temp_root.mkdir(parents=True, exist_ok=False)
    for source_position, row in enumerate(n3_rows):
        source_role = row.get("real_source") or row.get("generator")
        query = dict(sample_id=row["sample_id"], ancestor_id=row["ancestor_id"],
                     source_role=source_role, source_path=row["path"],
                     source_sha256=sha(Path(row["path"])),
                     identity_fields={key: row.get(key) for key in
                                      ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                                       "original_sha256", "source_sha256", "dataset_member")},
                     lineage_tokens=lineage_tokens(row), stratum_counts=Counter())
        pts, hashes = n3_signature(row)
        multi_pts, multi_hashes, multi_failures = multitime_signature(row)
        query.update(first_window_pts=pts, first_window_hashes=hashes.tolist(),
                     multitime_pts=multi_pts.tolist(), multitime_hashes=multi_hashes.tolist(),
                     multitime_failures=multi_failures)
        query_records.append(query)
        for stratum, offset, crf in (("first_window_reencode", 0, 30),
                                     ("offset_1_3s_reencode", 1 / 3, 30),
                                     ("offset_1s_reencode", 1, 36)):
            variant_path = temp_root / f"variant-{source_position:03d}-{stratum}.mp4"
            try:
                make_variant(row["path"], variant_path, offset, crf)
                variant_row = {**row, "path": str(variant_path),
                               "sample_id": f"variant-{source_position:03d}-{stratum}",
                               "expected_sha256": sha(variant_path)}
                n3_variant_pts, n3_variant_hashes = n3_signature(variant_row, use_cached_pts=False)
                b4_variant_pts, b4_variant_hashes = b4_signature(variant_row)
                variant_multi_pts, variant_multi_hashes, variant_multi_failures = multitime_signature(variant_row)
                positives.append({
                    "query_id": row["sample_id"],
                    "source_role": source_role,
                    "stratum": stratum,
                    "variant_id": f"variant-{source_position:03d}-{stratum}",
                    "variant_path": str(variant_path),
                    "variant_sha256": sha(variant_path),
                    "n3_sampled_pts": n3_variant_pts,
                    "b4_sampled_pts": b4_variant_pts,
                    "n3_signature": n3_variant_hashes.tolist(),
                    "b4_signature": b4_variant_hashes.tolist(),
                    "multitime_pts": variant_multi_pts.tolist(),
                    "multitime_signature": variant_multi_hashes.tolist(),
                    "multitime_failures": variant_multi_failures,
                    "construction_completed": True,
                })
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                positives.append({
                    "query_id": row["sample_id"], "source_role": source_role,
                    "stratum": stratum, "variant_id": f"variant-{source_position:03d}-{stratum}",
                    "construction_completed": False, "failure": repr(error),
                })
        if (source_position + 1) % 4 == 0:
            print(f"constructed positives {source_position + 1}/{len(n3_rows)}", flush=True)

    current_rows = [row for _, row in decoys]
    for index, row in enumerate(current_rows):
        qualified = qualifications[row["sample_id"]]
        requested, pts, hashes, decode_failures = signature_for_times(qualified, [0, 1/3, 2/3, 1])
        multi_pts, multi_hashes, multi_failures = multitime_signature(qualified)
        try:
            b4_pts, b4_hashes = b4_signature(qualified)
        except Exception as error:
            b4_pts, b4_hashes = [], np.empty((0, 4), dtype="<u8")
            decode_failures.append(repr(error))
        decoy_records.append({
            "sample_id": row["sample_id"], "ancestor_id": row["ancestor_id"], "split": row["split"],
            "role": row.get("archive_role") or row.get("generator") or "real",
            "identity_fields": {key: row.get(key) for key in
                                ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                                 "original_sha256", "source_sha256", "dataset_member")},
            "lineage_tokens": lineage_tokens(row),
            "requested_seconds": requested, "actual_pts": pts,
            "signature": b4_hashes.tolist(), "b4_sampled_pts": b4_pts,
            "native_probe_hashes": hashes.tolist(), "decode_failures": decode_failures,
            "multitime_pts": multi_pts.tolist(), "multitime_signature": multi_hashes.tolist(),
            "multitime_failures": multi_failures,
        })
        if (index + 1) % 16 == 0:
            print(f"decoded decoys {index + 1}/{len(current_rows)}", flush=True)
        free_now, run_now = guard_resources()
        if free_now < 40 * (1 << 30) or run_now > (1 << 30):
            raise RuntimeError("B8 resource stop threshold reached during decoy preparation")

    query_hashes = [np.asarray(row["first_window_hashes"], dtype="<u8") for row in query_records]
    valid_decoy_indices = [
        index for index, row in enumerate(decoy_records)
        if len(row["signature"]) == 4 and len(row["multitime_signature"]) >= 3
        and len(row["b4_sampled_pts"]) == 4
    ]
    decoy_hashes = [np.asarray(row["signature"], dtype="<u8") if index in valid_decoy_indices else None
                    for index, row in enumerate(decoy_records)]
    old_controls = json.loads((B7 / "replay-v2/screen-controls.json").read_text())
    old_pairs = {frozenset((item["n3_sample"], item["current_sample"]))
                 for item in old_controls["negative_control_pairs"]}
    old_pairs.update(frozenset(pair["samples"]) for pair in old_controls["known_positive_controls"])
    variant_targets = []
    for item in positives:
        if item["construction_completed"]:
            for pipeline, key in (("N3", "n3_signature"), ("B4", "b4_signature")):
                variant_targets.append({
                    "target_id": f"{item['variant_id']}:{pipeline}",
                    "signature": np.asarray(item[key], dtype="<u8"),
                    "multi_pts": item["multitime_pts"],
                    "multi_hashes": item["multitime_signature"],
                    "kind": "synthetic_pressure",
                })
    all_targets = [
        {"target_id": row["sample_id"], "signature": decoy_hashes[index],
         "cache_index": decoys[index][0], "multi_pts": row["multitime_pts"],
         "multi_hashes": row["multitime_signature"], "kind": "current"}
        for index, row in enumerate(decoy_records) if index in valid_decoy_indices
    ] + variant_targets
    target_by_id = {target["target_id"]: target for target in all_targets}
    candidate_union = set()
    candidate_routes = Counter()
    direct_media_sha_pairs = set()
    direct_lineage_pairs = set()
    for query in query_records:
        for decoy in decoy_records:
            left_fields, right_fields = query["identity_fields"], decoy["identity_fields"]
            if any(left_fields.get(key) and left_fields.get(key) == right_fields.get(key)
                   for key in ("expected_sha256", "original_sha256", "source_sha256")):
                pair = (query["sample_id"], decoy["sample_id"])
                direct_media_sha_pairs.add(pair)
                candidate_union.add(pair)
            left_lineage, right_lineage = set(query["lineage_tokens"]), set(decoy["lineage_tokens"])
            if left_lineage & right_lineage:
                pair = (query["sample_id"], decoy["sample_id"])
                direct_lineage_pairs.add(pair)
                candidate_union.add(pair)
    query_vectors = np.stack([n3["video"][row["cache_index"]].numpy() for row in n3_rows]).astype(np.float32)
    valid_decoys = [decoys[index] for index in valid_decoy_indices]
    target_vectors = np.stack([current["video"][index].numpy() for index, _ in valid_decoys]).astype(np.float32)
    query_vectors /= np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
    target_vectors /= np.maximum(np.linalg.norm(target_vectors, axis=1, keepdims=True), 1e-12)
    for qi, query in enumerate(query_records):
        similarities = query_vectors[qi] @ target_vectors.T
        global_rows = np.asarray([index for index, _ in valid_decoys], dtype=np.int64)
        top_indices = np.lexsort((global_rows, -similarities))[:min(50, len(valid_decoys))]
        for di in top_indices:
            selected_decoy_index = valid_decoy_indices[int(di)]
            candidate_union.add((query["sample_id"], decoy_records[selected_decoy_index]["sample_id"]))
            candidate_routes["embedding_top50"] += 1
        for pair in direct_lineage_pairs:
            if pair[0] == query["sample_id"]:
                candidate_routes["direct_lineage"] += 1
        for pair in direct_media_sha_pairs:
            if pair[0] == query["sample_id"]:
                candidate_routes["direct_media_sha"] += 1
        for target in all_targets:
            pair = (query["sample_id"], target["target_id"])
            result = first_window_hits(query_hashes[qi], target["signature"])
            if result["detected"]:
                candidate_union.add(pair)
                candidate_routes["first_window_hash"] += 1
    positive_eval = []
    for item in positives:
        if not item["construction_completed"]:
            continue
        query_hash = np.asarray(next(row for row in query_records
                                     if row["sample_id"] == item["query_id"])["first_window_hashes"], dtype="<u8")
        for pipeline, key in (("N3", "n3_signature"), ("B4", "b4_signature")):
            result = first_window_hits(query_hash, np.asarray(item[key], dtype="<u8"))
            pair = (item["query_id"], f"{item['variant_id']}:{pipeline}")
            query = next(row for row in query_records if row["sample_id"] == item["query_id"])
            target = target_by_id[pair[1]]
            multi = strict_increasing_triple(
                query["multitime_pts"], target["multi_pts"],
                np.asarray(query["multitime_hashes"], dtype="<u8"),
                np.asarray(target["multi_hashes"], dtype="<u8"))
            positive_eval.append({
                "query_id": item["query_id"], "source_role": item["source_role"],
                "stratum": item["stratum"], "variant_id": item["variant_id"],
                "pipeline": pipeline, "entered_candidate_union": pair in candidate_union,
                **result,
                "multi_time_detected": multi["detected"],
                "multi_time_witness": multi["witness"],
                "end_to_end_detected": pair in candidate_union and (result["detected"] or multi["detected"]),
            })
    negatives = []
    candidate_negative_pool = []
    for qi, query in enumerate(query_records):
        for di in valid_decoy_indices:
            decoy = decoy_records[di]
            key = frozenset((query["sample_id"], decoy["sample_id"]))
            if key in old_pairs:
                continue
            if (query["sample_id"], decoy["sample_id"]) in candidate_union:
                candidate_negative_pool.append((qi, di))
    candidate_negative_pool.sort(key=lambda pair: hashlib.sha256(
        f"B8-hard-negative-v1|{query_records[pair[0]]['sample_id']}|{decoy_records[pair[1]]['sample_id']}".encode()
    ).digest())
    hard_pairs = candidate_negative_pool[:200]
    hard_pair_set = set(hard_pairs)
    all_pairs = []
    for qi in range(len(query_records)):
        for di in valid_decoy_indices:
            key = frozenset((query_records[qi]["sample_id"], decoy_records[di]["sample_id"]))
            if key in old_pairs or (qi, di) in candidate_negative_pool or (qi, di) in hard_pair_set:
                continue
            all_pairs.append((qi, di))
    all_pairs.sort(key=lambda pair: hashlib.sha256(
        f"B8-negative-v1|{query_records[pair[0]]['sample_id']}|{decoy_records[pair[1]]['sample_id']}".encode()
    ).digest())
    chosen = all_pairs[:200]
    for label, pairs in (("candidate_union_hard_negative", hard_pairs),
                         ("candidate_union_external_negative", chosen)):
        for qi, di in pairs:
            result = first_window_hits(query_hashes[qi], decoy_hashes[di])
            query = query_records[qi]
            target = decoy_records[di]
            multi = strict_increasing_triple(
                query["multitime_pts"], target["multitime_pts"],
                np.asarray(query["multitime_hashes"], dtype="<u8"),
                np.asarray(target["multitime_signature"], dtype="<u8"))
            negatives.append({
                "control_group": label,
                "query_id": query_records[qi]["sample_id"],
                "left_ancestor": query_records[qi]["ancestor_id"],
                "target_id": decoy_records[di]["sample_id"],
                "right_ancestor": decoy_records[di]["ancestor_id"],
                "target_split": decoy_records[di]["split"],
                "target_role": decoy_records[di]["role"],
                "multi_time_detected": multi["detected"],
                "multi_time_witness": multi["witness"],
                **result,
            })
    review_root = RUN / "blind-review"
    review_root.mkdir(exist_ok=False)
    review_rows = []
    decoy_source_path = {row["sample_id"]: row["path"] for _, row in decoys}
    for number, (qi, di) in enumerate(hard_pairs, 1):
        query_id = query_records[qi]["sample_id"]
        current_id = decoy_records[di]["sample_id"]
        path = review_root / f"hard-negative-{number:04d}.jpg"
        digest = contact_sheet(n3_rows[qi]["path"], decoy_source_path[current_id], path,
                               f"Blind B8 hard negative {number:04d}")
        review_rows.append({
            "kind": "candidate-union-hard-negative",
            "pair_id": hashlib.sha256(f"{query_id}|{current_id}".encode()).hexdigest(),
            "left_sample": query_id,
            "right_sample": current_id,
            "left_role": query_records[qi]["source_role"],
            "right_role": decoy_records[di]["role"],
            "right_split": decoy_records[di]["split"],
            "contact_sheet": str(path.relative_to(RUN)),
            "contact_sheet_sha256": digest,
            "visual_decision": "",
            "reason": "",
        })
        if number % 25 == 0:
            free_now, run_now = guard_resources()
            if free_now < 40 * (1 << 30) or run_now > (1 << 30):
                raise RuntimeError("B8 resource stop threshold reached during contact-sheet rendering")
    import csv
    with (review_root / "hard-negative-review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_rows[0]) if review_rows else
                                ["kind", "pair_id", "left_sample", "right_sample", "visual_decision", "reason"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(review_rows)

    old = old_screen
    regression = b7_regression_audit()
    positive_control_summary = {}
    for stratum in ("first_window_reencode", "offset_1_3s_reencode", "offset_1s_reencode"):
        for pipeline in ("N3", "B4"):
            group = [item for item in positive_eval
                     if item["stratum"] == stratum and item["pipeline"] == pipeline]
            detected = sum(item["end_to_end_detected"] for item in group)
            positive_control_summary[f"{stratum}/{pipeline}"] = {
                "detected": detected,
                "n_independent_source_ancestors": len({item["query_id"] for item in group}),
                "n_measurements": len(group),
                "rate": detected / len(group) if group else None,
                "wilson_95": wilson(detected, len(group)),
            }
    external_negatives = [item for item in negatives
                          if item["control_group"] == "candidate_union_external_negative"]
    negative_interval, negative_queries = query_cluster_interval(external_negatives, 202612178)
    report = {
        "status": "pilot_completed",
        "run_id": "b8_screen_replay_v1/attempt-01",
        "detector_scores_computed": False,
        "weights_updated": False,
        "training_started": False,
        "old_b7_regression": {
            **regression,
            "positive_n": len(old["known_positive_controls"]),
            "first_window_recall": old.get("first_window_positive_recall"),
            "multitime_recall": old.get("positive_control_recall"),
            "negative_n": len(old["negative_control_pairs"]),
            "negative_flagged": old["negative_control_flagged"],
        },
        "pilot": {
            "b7_missing_signature_recheck": failure_recheck,
            "b7_missing_signature_recheck_count": len(failure_recheck),
            "n3_query_ancestors_selected": len(query_records),
            "n3_sources": dict(Counter(row["source_role"] for row in query_records)),
            "current_decoys": len(decoy_records),
            "current_decoys_with_first_and_multitime_signatures": len(valid_decoy_indices),
            "current_decoy_signature_failures": len(decoy_records) - len(valid_decoy_indices),
            "decoys_by_split": dict(Counter(row["split"] for row in decoy_records)),
            "decoys_by_role": dict(Counter(row["role"] for row in decoy_records)),
            "positive_strata_attempted": dict(Counter(item["stratum"] for item in positives)),
            "positive_strata_constructed": dict(Counter(item["stratum"] for item in positives if item["construction_completed"])),
            "positive_strata_failed": dict(Counter(item["stratum"] for item in positives if not item["construction_completed"])),
            "positive_end_to_end_detected": dict(Counter(item["stratum"] for item in positive_eval if item["end_to_end_detected"])),
            "positive_end_to_end_counts": dict(Counter(item["stratum"] for item in positive_eval)),
            "positive_entered_candidate_union": dict(Counter(item["stratum"] for item in positive_eval if item["entered_candidate_union"])),
            "positive_multi_time_detected": dict(Counter(item["stratum"] for item in positive_eval if item["multi_time_detected"])),
            "positive_control_summary": positive_control_summary,
            "positive_independent_ancestors_by_stratum": {
                stratum: len({item["query_id"] for item in positive_eval if item["stratum"] == stratum})
                for stratum in ("first_window_reencode", "offset_1_3s_reencode", "offset_1s_reencode")
            },
            "pilot_candidate_union_pairs": len(candidate_union),
            "pilot_candidate_routes": dict(candidate_routes),
            "pilot_direct_lineage_pairs": len(direct_lineage_pairs),
            "pilot_direct_media_sha_pairs": len(direct_media_sha_pairs),
            "negative_counts": dict(Counter(item["control_group"] for item in negatives)),
            "negative_flags": dict(Counter(item["control_group"] for item in negatives if item["multi_time_detected"])),
            "external_negative_multitime_flag_rate": (
                sum(item["multi_time_detected"] for item in external_negatives) / len(external_negatives)
                if external_negatives else None),
            "external_negative_query_cluster_bootstrap_95": negative_interval,
            "external_negative_effective_query_ancestors": negative_queries,
            "external_negative_effective_target_ancestors": len({item["right_ancestor"] for item in external_negatives}),
            "hard_negative_pool_available": len(candidate_negative_pool),
            "external_negative_pool_available": len(all_pairs),
            "hard_negative_blind_review_sheets": len(review_rows),
            "hard_negative_review_manifest": "blind-review/hard-negative-review.csv",
            "failures": failures,
            "positive_details": positive_eval,
            "negative_details": negatives,
            "query_records": query_records,
            "decoy_records": decoy_records,
        },
        "pilot_pass": (
            all(
                sum(row["stratum"] == stratum and row["pipeline"] == pipeline
                    for row in positive_eval) >= 5
                and sum(row["end_to_end_detected"] for row in positive_eval
                        if row["stratum"] == stratum and row["pipeline"] == pipeline) /
                max(1, sum(row["stratum"] == stratum and row["pipeline"] == pipeline
                           for row in positive_eval)) >= 0.8
                for stratum in ("first_window_reencode", "offset_1_3s_reencode", "offset_1s_reencode")
                for pipeline in ("N3", "B4")
            )
            and len(chosen) == 200
            and sum(row["multi_time_detected"] for row in external_negatives) <= 2
        ),
        "wall_seconds": time.monotonic() - started,
        "cloud_free_bytes_before": free_before,
        "run_bytes_before": run_bytes_before,
    }
    write_json(RUN / "pilot-audit.json", report)
    print(json.dumps({key: report["pilot"].get(key) for key in (
        "n3_query_ancestors_selected", "n3_sources", "current_decoys", "decoys_by_split",
        "positive_strata_constructed", "positive_end_to_end_detected", "negative_counts",
        "negative_flags", "hard_negative_pool_available", "external_negative_pool_available")}, sort_keys=True))
    print(json.dumps({"pilot_pass": report["pilot_pass"], "failures": len(failures),
                      "detector_scores_computed": False}, sort_keys=True))


if __name__ == "__main__":
    RUN.mkdir(parents=True, exist_ok=True)
    pilot()
