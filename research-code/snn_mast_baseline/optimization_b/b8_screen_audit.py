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

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import av
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
B8_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1"
RUN = B8_ROOT / "attempt-04"
N3 = ROOT / "runs/r016_training_20261201/n3"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B7 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
N3_PRODUCER = ROOT / "runs/r016_training_20261201/code"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
XCLIP = ROOT / "cache/xclip-base-patch16-d6184e3/model.safetensors"
XCLIP_SHA = "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"
N3_MANIFEST_SHA = "0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838"
N3_FEATURES_SHA = "5b0998a8dacd7fde618fb72d9472c2b85dbb3aed9dd35c8c913af2c9f9ff06d9"
CURRENT_CACHE_SHA = "bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7"
QUALIFICATION_SHA = "2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622"
B7_SCREEN_SHA = "b73d564ca0acd6853879e9306a091179632885cc5ac78b18dffce9493f879d7a"
B7_CONTROLS_SHA = "dfd49f5b9c50a50d7a8e29e4ec9d8eed65e5837d84d7a542f5303d63aefda67a"
B7_CONFIG_SHA = "f7f4f7e21eb1610f6ec6988885fa8fe74b25855ac9b05844757ed673fe847bca"
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
sys.path.insert(0, str(N3_PRODUCER))
EXCLUDED_N3 = {
    "youtube:75SB1Y31Gb8",
    "youtube:rXizuvr09GI",
    "youtube:8Av_GKMjC1c",
    "genvideo-pika-asset:Pika_9081",
    "genvideo-pika-asset:Pika_9179",
    "genvideo-pika-asset:Pika_1149",
}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b8_screen_core import (
    first_window_hits,
    frame_hashes,
    normalize_embeddings,
    phash64,
    resized_rgb_160_96,
    strict_increasing_triple,
)
from b8_screen_verify import rebuild_candidate_union, verify_routes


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
    usage = __import__("shutil").disk_usage(B8_ROOT)
    if usage.free < 40 * (1 << 30):
        raise RuntimeError(f"Cloud free-space stop line reached: {usage.free}")
    total = sum(path.stat().st_size for path in B8_ROOT.rglob("*") if path.is_file())
    if total > (1 << 30):
        raise RuntimeError(f"B8 run directory exceeded 1 GiB: {total}")
    return usage.free, total


def verify_frozen_assets():
    expected = {
        N3 / "manifest.jsonl": N3_MANIFEST_SHA,
        N3 / "features.pt": N3_FEATURES_SHA,
        CURRENT: CURRENT_CACHE_SHA,
        QUALIFICATION: QUALIFICATION_SHA,
        PUBLIC: PUBLIC_SHA,
        XCLIP: XCLIP_SHA,
        B7 / "replay-v2/b7_screen_controls.py": B7_SCREEN_SHA,
        B7 / "replay-v2/screen-controls.json": B7_CONTROLS_SHA,
        B7 / "research/records/2026-12-04-snn-propagation/optimization-b/B7_CONFIG.json": B7_CONFIG_SHA,
    }
    actual = {str(path): sha(path) for path in expected}
    mismatches = {
        path: {"expected": digest, "actual": actual[str(path)]}
        for path, digest in expected.items() if actual[str(path)] != digest
    }
    if mismatches:
        raise ValueError(f"B8 frozen asset SHA mismatch: {mismatches}")
    return {str(path): digest for path, digest in expected.items()}


def verify_library_denominators(n3, current):
    n3_train = [
        row for row in n3["rows"]
        if row["split"] == "train" and row.get("condition", "original") == "original"
    ]
    n3_by_source = Counter(
        row.get("real_source") or row.get("generator") for row in n3_train
    )
    current_by_split = Counter(row["split"] for row in current["rows"])
    current_by_role_split = Counter(
        (row["split"], row.get("archive_role") or row.get("generator") or "real")
        for row in current["rows"]
    )
    observed = {
        "n3_train_rows": len(n3_train),
        "n3_train_ancestors": len({row["ancestor_id"] for row in n3_train}),
        "n3_by_source": dict(n3_by_source),
        "current_by_split": dict(current_by_split),
        "current_by_role_split": {
            f"{split}/{role}": count
            for (split, role), count in current_by_role_split.items()
        },
    }
    expected_sources = {"kinetics400": 9780, "pika": 9780}
    expected_splits = {"train": 1197, "calibration": 400, "development_test": 3000}
    if len(n3_train) != 19560 or len({row["ancestor_id"] for row in n3_train}) != 19560:
        raise ValueError(f"N3 frozen training denominator mismatch: {observed}")
    if dict(n3_by_source) != expected_sources:
        raise ValueError(f"N3 source denominator mismatch: {observed}")
    if dict(current_by_split) != expected_splits or len(current["rows"]) != 4597:
        raise ValueError(f"Current library denominator mismatch: {observed}")
    for split, roles in (
        ("train", {"real": 399, "HunyuanVideo": 399, "Wan2.1": 399}),
        ("calibration", {"real": 400}),
        ("development_test", {"real": 1000, "HunyuanVideo": 1000, "Wan2.1": 1000}),
    ):
        actual = {
            role: current_by_role_split[(split, role)]
            for role in roles
        }
        if actual != roles:
            raise ValueError(f"Current role denominator mismatch for {split}: {actual}")
    return observed


def select_rows(n3, current):
    n3_rows = []
    for role in ("kinetics400", "pika"):
        group = [(index, row) for index, row in enumerate(n3["rows"])
                 if row["split"] == "train"
                 and row.get("condition", "original") == "original"
                 and row["sample_id"] not in EXCLUDED_N3
                 and (row.get("real_source") or row.get("generator")) == role]
        group.sort(key=lambda pair: hashlib.sha256(
            f"B8-positive-v1|{pair[1]['sample_id']}".encode()).digest())
        unique_ancestors = {}
        for index, row in group:
            unique_ancestors.setdefault(row["ancestor_id"], (index, row))
        n3_rows.extend(
            dict(row, cache_index=index)
            for index, row in list(unique_ancestors.values())[:12]
        )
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
    decoys.sort(key=lambda pair: pair[0])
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
                    chosen[pending] = (pts, frame)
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
        pts, frame = chosen[index]
        pts_out.append(str(pts))
        frames.append(frame)
    return requested, pts_out, frames, failures


def signature_for_times(row, times):
    requested, pts, frames, failures = decode_target_frames(row, times)
    signatures = [frame_hashes(rgb) for rgb in frames]
    hashes = np.asarray(signatures, dtype="<u8")
    relative = np.asarray([float(value) for value in pts], dtype=np.float64)
    return requested, relative, hashes, failures


def multitime_signature(row):
    from PIL import Image

    fixed = (
        Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1),
        Fraction(2), Fraction(3), Fraction(4), Fraction(6),
        Fraction(8), Fraction(12), Fraction(16), Fraction(24), Fraction(32),
    )
    timestamps, signatures, failures = [], [], []
    with av.open(row["path"]) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if stream.duration is not None:
            duration = Fraction(stream.duration) * stream.time_base
        elif container.duration is not None:
            duration = Fraction(container.duration, av.time_base)
        else:
            raise ValueError("missing usable video duration")
        if duration < 1:
            failures.append("short_clip_under_1s")
        requested = sorted(set(
            [value for value in fixed if value < duration] +
            [duration * Fraction(numerator, 10) for numerator in (1, 3, 5, 7, 9)]
        ))
        cursor, origin, previous = 0, None, None
        seen_pts = set()
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            relative = pts - origin
            if previous is not None and relative <= previous[0]:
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
                    resized = resized_rgb_160_96(selected_frame)
                    gray = np.asarray(Image.fromarray(resized).convert("L"))
                    timestamps.append(selected_relative)
                    signatures.append((
                        phash64(gray),
                        phash64(gray[10:86, 16:144]),
                    ))
                    seen_pts.add(selected_pts)
                cursor += 1
            if cursor == len(requested):
                break
            previous = (relative, pts, frame)
    if len(timestamps) < 3:
        failures.append("fewer_than_three_distinct_pts")
    return [str(value) for value in timestamps], np.asarray(signatures, dtype="<u8"), failures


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
                frames_by_pts[timestamp] = frame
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
                frames_by_ordinal[ordinal] = frame
            if ordinal >= max(selected):
                break
    if set(frames_by_ordinal) != selected:
        raise ValueError(f"B4 native first-window frame missing: {row['sample_id']}")
    frames = [frames_by_ordinal[index] for index in sorted(selected)]
    pts = [str(Fraction(selected_pts[index]) * Fraction(live["stream"]["time_base"]))
           for index in sorted(selected)]
    return pts, np.asarray([frame_hashes(frame) for frame in frames], dtype="<u8")


def b4_variant_signature(path):
    from bisect import bisect_right

    selected_frames = []
    selected_pts = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = []
        pts = []
        time_base = Fraction(stream.time_base)
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"variant has a frame without native PTS: {path}")
            point = Fraction(frame.pts) * frame.time_base
            if pts and point <= pts[-1]:
                raise ValueError(f"variant has non-increasing native PTS: {path}")
            if not pts:
                origin = point
            pts.append(point - origin)
            frames.append(frame)
            if pts[-1] >= Fraction(3, 8):
                break
        if not frames or pts[-1] < Fraction(3, 8):
            raise ValueError(f"variant has no native start PTS: {path}")
        for step in range(4):
            index = bisect_right(pts, Fraction(step, 8)) - 1
            if index < 0:
                raise ValueError("B4 grid target has no preceding physical frame")
            selected_frames.append(frames[index])
            selected_pts.append(pts[index])
    if len(set(selected_pts)) != 4:
        raise ValueError("B4 variant cannot provide four distinct physical PTS")
    return [str(value) for value in selected_pts], np.asarray(
        [frame_hashes(frame) for frame in selected_frames], dtype="<u8"
    )


def make_variant(source, destination, offset_seconds, crf):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset_seconds),
        "-i", str(source), "-an",
        "-frames:v", "48", "-c:v", "libx264", "-crf", str(crf),
        "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-y", str(destination),
    ]
    subprocess.run(command, capture_output=True, check=True, timeout=120)


def control_rgb(path, pipeline):
    if pipeline == "N3":
        from features import decode

        pixels, _ = decode(path, match_three_fps=True)
        return pixels.contiguous()
    if pipeline != "B4":
        raise ValueError(f"unknown control sampling pipeline: {pipeline}")
    from cache_native_pairs import interpolate_grid, normalize_pixels

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        first = next(container.decode(stream), None)
        if first is None or first.pts is None or first.time_base is None:
            raise ValueError(f"control has no native start PTS: {path}")
        grid_row = {
            "path": str(path),
            "stream": {"time_base": str(first.time_base)},
            "window_start_pts": int(first.pts),
        }
    return normalize_pixels(interpolate_grid(grid_row))


def opaque_control_id(variant_id, pipeline):
    return hashlib.sha256(
        f"B8-control-vector-v1|{variant_id}|{pipeline}".encode()
    ).hexdigest()


def embed_synthetic_controls(positives):
    worker_script = Path(__file__).resolve().with_name("b8_variant_embedding.py")
    batches_root = RUN / "variant-batches"
    batches_root.mkdir(exist_ok=False)
    vector_by_opaque_id = {}
    inputs = []
    for item in positives:
        if not item["construction_completed"]:
            continue
        for pipeline in ("N3", "B4"):
            opaque_id = opaque_control_id(item["variant_id"], pipeline)
            pixels = control_rgb(item["variant_path"], pipeline)
            inputs.append((opaque_id, pixels))
    for start in range(0, len(inputs), 8):
        group = inputs[start:start + 8]
        batch_path = batches_root / f"batch-{start // 8:03d}.pt"
        manifest_path = batches_root / f"batch-{start // 8:03d}.json"
        torch.save(torch.stack([pixels for _, pixels in group]), batch_path)
        manifest = {"opaque_target_ids": [opaque_id for opaque_id, _ in group]}
        write_json(manifest_path, manifest)
        subprocess.run(
            [sys.executable, str(worker_script), str(batch_path), str(manifest_path)],
            check=True,
        )
        vectors_file = manifest_path.with_name(manifest_path.stem + "-vectors.json")
        encoded = json.loads(vectors_file.read_text())
        if encoded["opaque_target_ids"] != manifest["opaque_target_ids"]:
            raise ValueError("synthetic control embedding IDs changed")
        vectors = np.asarray(encoded["vectors"], dtype=np.float32)
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("invalid synthetic control embedding matrix")
        vector_by_opaque_id.update(zip(manifest["opaque_target_ids"], vectors, strict=True))
        batch_path.unlink()
        manifest_path.unlink()
        vectors_file.unlink()
        guard_resources()
    expected = {
        opaque_control_id(item["variant_id"], pipeline)
        for item in positives if item["construction_completed"]
        for pipeline in ("N3", "B4")
    }
    if set(vector_by_opaque_id) != expected:
        raise ValueError("synthetic control vector coverage differs from constructed controls")
    return vector_by_opaque_id


def contact_sheet(left_path, right_path, destination, title):
    from PIL import Image, ImageDraw

    tiles = []
    for path in (left_path, right_path):
        requested, pts, frames, failures = decode_target_frames(
            {"path": str(path)}, [0.0, 1 / 3, 2 / 3, 1.0])
        if failures or len(frames) != 4:
            raise ValueError(f"could not render blind review sheet for {path}: {failures}")
        for frame in frames:
            if isinstance(frame, av.VideoFrame):
                frame = frame.to_ndarray(format="rgb24")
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


def hash_health(records, field):
    by_channel = Counter()
    total_by_channel = Counter()
    invalid_rows = 0
    for row in records:
        value = row.get(field)
        if value is None:
            invalid_rows += 1
            continue
        hashes = np.asarray(value, dtype="<u8")
        if hashes.ndim != 2 or hashes.shape[1] != 4:
            invalid_rows += 1
            continue
        for channel in range(4):
            by_channel[channel] += int(np.count_nonzero(hashes[:, channel] == 0))
            total_by_channel[channel] += len(hashes)
    return {
        "rows_without_four_channel_signature": invalid_rows,
        "zero_hashes_by_channel": dict(by_channel),
        "hashes_by_channel": dict(total_by_channel),
    }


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


def b7_regression_audit(n3, current, qualifications, saved):
    n3_by_id = {
        row["sample_id"]: row for row in n3["rows"]
        if row["split"] == "train" and row.get("condition", "original") == "original"
    }
    current_by_id = {row["sample_id"]: row for row in current["rows"]}

    def corrected_signature(pool, sample_id):
        if pool == "N3":
            row = n3_by_id[sample_id]
            pts, hashes = n3_signature(row)
            multi_pts, multi_hashes, failures = multitime_signature(row)
        else:
            row = qualifications[sample_id]
            pts, hashes = b4_signature(row)
            multi_pts, multi_hashes, failures = multitime_signature(row)
        if failures:
            raise ValueError(f"{pool}/{sample_id} multitime decode failures: {failures}")
        return ([str(Fraction(value)) for value in pts], hashes, list(multi_pts), multi_hashes)

    positives = []
    for item in saved["known_positive_controls"]:
        try:
            left, right = (corrected_signature("B4", sample_id) for sample_id in item["samples"])
            first = first_window_hits(left[1], right[1])
            multi = strict_increasing_triple(left[2], right[2], left[3], right[3])
            positives.append({"pair": item["candidate_number"],
                              "first_window_detected": first["detected"],
                              "multitime_detected": multi["detected"],
                              "failure": None})
        except Exception as error:
            positives.append({"pair": item["candidate_number"], "failure": repr(error)})
    negatives = []
    for item in saved["negative_control_pairs"]:
        try:
            left = corrected_signature("N3", item["n3_sample"])
            right = corrected_signature("B4", item["current_sample"])
            first = first_window_hits(left[1], right[1])
            multi = strict_increasing_triple(left[2], right[2], left[3], right[3])
            negatives.append({"n3_sample": item["n3_sample"], "current_sample": item["current_sample"],
                              "first_window_detected": first["detected"],
                              "multitime_detected": multi["detected"],
                              "failure": None})
        except Exception as error:
            negatives.append({"n3_sample": item["n3_sample"], "current_sample": item["current_sample"],
                              "failure": repr(error)})
    valid_positives = [item for item in positives if item.get("failure") is None]
    valid_negatives = [item for item in negatives if item.get("failure") is None]
    return {
        "status": "historical_regression_only",
        "positive_n": len(positives),
        "positive_valid_n": len(valid_positives),
        "positive_first_window_detected": sum(item["first_window_detected"] for item in valid_positives),
        "positive_multitime_detected": sum(item["multitime_detected"] for item in valid_positives),
        "negative_n": len(negatives),
        "negative_valid_n": len(valid_negatives),
        "negative_first_window_flagged": sum(item["first_window_detected"] for item in valid_negatives),
        "negative_multitime_flagged": sum(item["multitime_detected"] for item in valid_negatives),
        "positives": positives,
        "negatives": negatives,
        "used_as_new_independent_controls": False,
    }


def pilot():
    started = time.monotonic()
    free_before, run_bytes_before = guard_resources()
    asset_hashes = verify_frozen_assets()
    n3 = torch.load(N3 / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    current = torch.load(CURRENT, map_location="cpu", weights_only=True, mmap=True)
    library_denominators = verify_library_denominators(n3, current)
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
            first_pts, first_hashes = b4_signature(qualified)
            result["b4_first_window_redecoded"] = True
            result["b4_first_window_native_pts"] = first_pts
            result["b4_first_window_hashes"] = first_hashes.tolist()
            multi_pts, multi_hashes, failures = multitime_signature(qualified)
            result["b4_multitime_native_pts"] = multi_pts
            result["b4_multitime_hashes"] = multi_hashes.tolist()
            result["b4_multitime_redecoded"] = len(multi_hashes) >= 3 and not failures
            result["decode_failures"] = failures
        except Exception as error:
            result["failure"] = repr(error)
        failure_recheck.append(result)
    query_records, decoy_records, positives, failures = [], [], [], []
    temp_root = RUN / "pilot-media"
    temp_root.mkdir(parents=True, exist_ok=False)
    positive_strata = ("first_window_reencode", "offset_1_3s_reencode", "offset_1s_reencode")
    source_rank = {
        row["sample_id"]: rank
        for source_role in ("kinetics400", "pika")
        for rank, row in enumerate(
            sorted(
                (candidate for candidate in n3_rows
                 if (candidate.get("real_source") or candidate.get("generator")) == source_role),
                key=lambda candidate: hashlib.sha256(
                    f"B8-positive-v1|{candidate['sample_id']}".encode()).digest(),
            )
        )
    }
    for source_position, row in enumerate(n3_rows):
        source_role = row.get("real_source") or row.get("generator")
        source_sha = None
        source_sha_failure = None
        try:
            source_sha = sha(Path(row["path"]))
            if source_sha != row.get("expected_sha256"):
                raise ValueError("N3 source media SHA differs from frozen cache row")
        except Exception as error:
            source_sha_failure = repr(error)
            failures.append({
                "sample_id": row["sample_id"],
                "stage": "source_media_sha",
                "reason": source_sha_failure,
            })
        query = dict(sample_id=row["sample_id"], ancestor_id=row["ancestor_id"],
                     source_role=source_role, source_path=row["path"],
                     source_sha256=source_sha,
                     identity_fields={key: row.get(key) for key in
                                      ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                                       "original_sha256", "source_sha256", "dataset_member", "path")},
                     lineage_tokens=lineage_tokens(row), stratum_counts=Counter())
        try:
            pts, hashes = n3_signature(row)
            first_window_failure = None
            first_window_hashes = hashes.tolist()
        except Exception as error:
            pts, first_window_hashes = [], None
            first_window_failure = repr(error)
            failures.append({
                "sample_id": row["sample_id"],
                "stage": "query_first_window_signature",
                "reason": first_window_failure,
            })
        try:
            multi_pts, multi_hashes, multi_failures = multitime_signature(row)
        except Exception as error:
            multi_pts, multi_hashes = [], np.empty((0, 2), dtype="<u8")
            multi_failures = [repr(error)]
            failures.append({
                "sample_id": row["sample_id"],
                "stage": "query_multitime_signature",
                "reason": repr(error),
            })
        query.update(first_window_pts=pts, first_window_hashes=first_window_hashes,
                     multitime_pts=list(multi_pts), multitime_hashes=multi_hashes.tolist(),
                     first_window_failure=first_window_failure,
                     source_sha_failure=source_sha_failure,
                     multitime_failures=multi_failures)
        query_records.append(query)
        stratum = positive_strata[source_rank[row["sample_id"]] % len(positive_strata)]
        offset, crf = {
            "first_window_reencode": (0, 30),
            "offset_1_3s_reencode": (1 / 3, 30),
            "offset_1s_reencode": (1, 36),
        }[stratum]
        variant_path = temp_root / f"variant-{source_position:03d}-{stratum}.mp4"
        try:
            if source_sha_failure:
                raise ValueError(f"source media identity failed: {source_sha_failure}")
            make_variant(row["path"], variant_path, offset, crf)
            variant_row = {**row, "path": str(variant_path),
                           "sample_id": f"variant-{source_position:03d}-{stratum}",
                           "expected_sha256": sha(variant_path)}
            n3_variant_pts, n3_variant_hashes = n3_signature(variant_row, use_cached_pts=False)
            b4_variant_pts, b4_variant_hashes = b4_variant_signature(variant_path)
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
                "multitime_pts": list(variant_multi_pts),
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
            guard_resources()

    current_rows = [row for _, row in decoys]
    for index, row in enumerate(current_rows):
        qualified = qualifications[row["sample_id"]]
        requested = [0, 1/3, 2/3, 1]
        pts, hashes, decode_failures = [], np.empty((0, 4), dtype="<u8"), []
        multi_pts, multi_hashes, multi_failures = (
            [], np.empty((0, 2), dtype="<u8"), []
        )
        try:
            if sha(Path(row["path"])) != row["expected_sha256"]:
                raise ValueError("current media SHA differs from frozen cache row")
            requested, pts, hashes, decode_failures = signature_for_times(
                qualified, requested
            )
        except Exception as error:
            decode_failures.append(repr(error))
        try:
            if sha(Path(row["path"])) != row["expected_sha256"]:
                raise ValueError("current media SHA differs from frozen cache row")
            multi_pts, multi_hashes, multi_failures = multitime_signature(qualified)
        except Exception as error:
            multi_failures.append(repr(error))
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
                                 "original_sha256", "source_sha256", "dataset_member", "path")},
            "lineage_tokens": lineage_tokens(row),
            "requested_seconds": requested, "actual_pts": pts,
            "signature": b4_hashes.tolist(), "b4_sampled_pts": b4_pts,
            "native_probe_hashes": hashes.tolist(), "decode_failures": decode_failures,
            "multitime_pts": list(multi_pts), "multitime_signature": multi_hashes.tolist(),
            "multitime_failures": multi_failures,
        })
        if (index + 1) % 16 == 0:
            print(f"decoded decoys {index + 1}/{len(current_rows)}", flush=True)
        free_now, run_now = guard_resources()
        if free_now < 40 * (1 << 30) or run_now > (1 << 30):
            raise RuntimeError("B8 resource stop threshold reached during decoy preparation")

    query_hashes = [
        np.asarray(row["first_window_hashes"], dtype="<u8")
        if row["first_window_hashes"] is not None else None
        for row in query_records
    ]
    first_window_indices = [
        index for index, row in enumerate(decoy_records)
        if len(row["signature"]) == 4 and len(row["b4_sampled_pts"]) == 4
    ]
    multitime_valid_indices = [
        index for index, row in enumerate(decoy_records)
        if index in first_window_indices and len(row["multitime_signature"]) >= 3
        and len(row["multitime_pts"]) == len(row["multitime_signature"])
        and len(set(row["multitime_pts"])) == len(row["multitime_pts"])
    ]
    query_multitime_valid_indices = [
        index for index, row in enumerate(query_records)
        if len(row["multitime_hashes"]) >= 3
        and len(row["multitime_pts"]) == len(row["multitime_hashes"])
        and len(set(row["multitime_pts"])) == len(row["multitime_pts"])
    ]
    decoy_hashes = [np.asarray(row["signature"], dtype="<u8") if index in first_window_indices else None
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
    current_targets = [
        {"target_id": row["sample_id"], "signature": decoy_hashes[index],
         "cache_index": decoys[index][0], "multi_pts": row["multitime_pts"],
         "multi_hashes": row["multitime_signature"], "kind": "current"}
        for index, row in enumerate(decoy_records) if index in first_window_indices
    ]
    all_targets = current_targets
    target_by_id = {target["target_id"]: target for target in all_targets}
    candidate_routes = {
        name: set() for name in (
            "direct_lineage", "direct_media_sha", "first_window_hash",
            "first_window_embedding", "embedding_top50",
        )
    }
    direct_media_sha_pairs = set()
    direct_lineage_pairs = set()
    for query in query_records:
        for decoy in decoy_records:
            left_fields, right_fields = query["identity_fields"], decoy["identity_fields"]
            if any(left_fields.get(key) and left_fields.get(key) == right_fields.get(key)
                   for key in ("expected_sha256", "original_sha256", "source_sha256")):
                pair = (query["sample_id"], decoy["sample_id"])
                direct_media_sha_pairs.add(pair)
                candidate_routes["direct_media_sha"].add(pair)
            left_lineage, right_lineage = set(query["lineage_tokens"]), set(decoy["lineage_tokens"])
            if left_lineage & right_lineage:
                pair = (query["sample_id"], decoy["sample_id"])
                direct_lineage_pairs.add(pair)
                candidate_routes["direct_lineage"].add(pair)
    query_vectors = normalize_embeddings(np.stack(
        [n3["video"][row["cache_index"]].numpy() for row in n3_rows]
    ))
    target_vectors = normalize_embeddings(np.stack(
        [current["video"][index].numpy() for index, _ in decoys]
    ))
    synthetic_vectors_by_id = embed_synthetic_controls(positives)
    synthetic_ids = sorted(synthetic_vectors_by_id)
    synthetic_vectors = normalize_embeddings(np.stack(
        [synthetic_vectors_by_id[target_id] for target_id in synthetic_ids]
    )) if synthetic_ids else np.empty((0, query_vectors.shape[1]), dtype=np.float32)
    synthetic_target_record = {}
    synthetic_items = {item["variant_id"]: item for item in positives
                       if item["construction_completed"]}
    synthetic_pipelines = ("N3", "B4")
    for item in synthetic_items.values():
        for pipeline in synthetic_pipelines:
            target_id = opaque_control_id(item["variant_id"], pipeline)
            synthetic_target_record[target_id] = {
                "target_id": target_id,
                "signature": np.asarray(item[f"{pipeline.lower()}_signature"], dtype="<u8"),
                "multi_pts": item["multitime_pts"],
                "multi_hashes": item["multitime_signature"],
                "kind": "synthetic_pressure",
                "vector": synthetic_vectors_by_id[target_id],
            }
    target_by_id.update(synthetic_target_record)
    all_targets.extend(synthetic_target_record.values())
    blind_root = RUN / "blind-candidate"
    blind_root.mkdir(exist_ok=False)
    truth_root = RUN / "truth-private"
    truth_root.mkdir(mode=0o700, exist_ok=False)
    truth_path = truth_root / "positive-map.json"
    truth_map_rows = [
        {
            "target_id": opaque_control_id(item["variant_id"], pipeline),
            "query_id": item["query_id"],
            "variant_id": item["variant_id"],
            "stratum": item["stratum"],
            "source_role": item["source_role"],
            "pipeline": pipeline,
        }
        for item in positives if item["construction_completed"]
        for pipeline in synthetic_pipelines
    ]
    blind_payload = {
        "queries": [
            {
                "sample_id": row["sample_id"],
                "identity_fields": query_records[index]["identity_fields"],
                "video_vector": query_vectors[index].tolist(),
                "first_window_hashes": (
                    query_hashes[index].tolist() if query_hashes[index] is not None else None
                ),
            }
            for index, row in enumerate(query_records)
        ],
        "decoys": [
            {
                "sample_id": row["sample_id"],
                "identity_fields": row["identity_fields"],
                "cache_index": decoys[index][0],
                "video_vector": target_vectors[index].tolist(),
                "first_window_hashes": (
                    decoy_hashes[index].tolist() if index in first_window_indices else None
                ),
            }
            for index, row in enumerate(decoy_records)
        ],
        "synthetic_targets": [
            {
                "target_id": target["target_id"],
                "candidate_row": 4597 + position,
                "video_vector": target["vector"].tolist(),
                "first_window_hashes": target["signature"].tolist(),
            }
            for position, target in enumerate(
                synthetic_target_record[key] for key in sorted(synthetic_target_record)
            )
        ],
    }
    candidate_input_path = blind_root / "candidate-input.json"
    candidate_output_path = blind_root / "candidate-output.json"
    write_json(candidate_input_path, blind_payload)
    guard_resources()
    candidate_script = Path(__file__).resolve().with_name("b8_screen_candidates.py")
    subprocess.run(
        [sys.executable, str(candidate_script), str(candidate_input_path), str(candidate_output_path)],
        check=True,
        timeout=1800,
    )
    guard_resources()
    candidate_output = json.loads(candidate_output_path.read_text())
    candidate_routes = {
        name: {tuple(pair) for pair in pairs}
        for name, pairs in candidate_output["routes"].items()
    }
    expected_top50_pairs = len(query_records) * min(
        50, len(decoys) + len(synthetic_target_record)
    )
    if len(candidate_routes["embedding_top50"]) != expected_top50_pairs:
        raise AssertionError("pilot top-50 route count differs from query × target denominator")
    verifier_targets = [
        {
            "target_id": row["target_id"],
            "candidate_row": row["candidate_row"],
            "vector": np.asarray(row["video_vector"], dtype=np.float32),
            "signature": np.asarray(row["first_window_hashes"], dtype="<u8"),
        }
        for row in blind_payload["synthetic_targets"]
    ]
    independent_routes, independently_rebuilt_union = rebuild_candidate_union(
        [row["sample_id"] for row in blind_payload["queries"]],
        [row["sample_id"] for row in blind_payload["decoys"]],
        blind_payload["queries"],
        blind_payload["decoys"],
        first_window_indices,
        np.asarray([row["video_vector"] for row in blind_payload["queries"]], dtype=np.float32),
        np.asarray([row["video_vector"] for row in blind_payload["decoys"]], dtype=np.float32),
        [
            np.asarray(row["first_window_hashes"], dtype="<u8")
            if row["first_window_hashes"] is not None else None
            for row in blind_payload["queries"]
        ],
        decoy_hashes,
        verifier_targets,
    )
    verify_routes(candidate_routes, independent_routes)
    candidate_union = set().union(*candidate_routes.values())
    if set(map(tuple, candidate_output["candidate_union"])) != candidate_union:
        raise AssertionError("candidate output union differs from its route sets")
    if independently_rebuilt_union != candidate_union:
        raise AssertionError("independent candidate-union rebuild differs")
    write_json(truth_path, {"controls": truth_map_rows})
    truth_path.chmod(0o600)
    truth_map = {
        row["target_id"]: row for row in json.loads(truth_path.read_text())["controls"]
    }
    truth_target_ids = {
        (row["variant_id"], row["pipeline"]): target_id
        for target_id, row in truth_map.items()
    }
    positive_eval = []
    for item in positives:
        if not item["construction_completed"]:
            continue
        query = next(row for row in query_records if row["sample_id"] == item["query_id"])
        query_hash = (
            np.asarray(query["first_window_hashes"], dtype="<u8")
            if query["first_window_hashes"] is not None else None
        )
        for pipeline, key in (("N3", "n3_signature"), ("B4", "b4_signature")):
            result = first_window_hits(query_hash, np.asarray(item[key], dtype="<u8")) \
                if query_hash is not None else {
                    "hit_count": None, "shift": None, "matched_frames": [], "detected": False,
                }
            target_id = truth_target_ids[(item["variant_id"], pipeline)]
            pair = (item["query_id"], target_id)
            query = next(row for row in query_records if row["sample_id"] == item["query_id"])
            target = target_by_id[target_id]
            first_window_cosine = float(
                query_vectors[next(index for index, row in enumerate(query_records)
                                   if row["sample_id"] == item["query_id"])]
                @ normalize_embeddings(np.asarray(target["vector"], dtype=np.float32).reshape(1, -1))[0]
            )
            first_window_embedding_detected = first_window_cosine >= .985
            multi_evaluable = (
                len(query["multitime_pts"]) >= 3
                and len(query["multitime_pts"]) == len(query["multitime_hashes"])
                and len(target["multi_pts"]) >= 3
                and len(target["multi_pts"]) == len(target["multi_hashes"])
            )
            multi = strict_increasing_triple(
                query["multitime_pts"], target["multi_pts"],
                np.asarray(query["multitime_hashes"], dtype="<u8"),
                np.asarray(target["multi_hashes"], dtype="<u8"),
            ) if multi_evaluable else {"detected": False, "witness": None}
            positive_eval.append({
                "query_id": item["query_id"], "source_role": item["source_role"],
                "stratum": item["stratum"], "variant_id": item["variant_id"],
            "pipeline": pipeline, "entered_candidate_union": pair in candidate_union,
                "first_window_cosine": first_window_cosine,
                "first_window_embedding_detected": first_window_embedding_detected,
                **result,
                "multi_time_evaluable": multi_evaluable,
                "multi_time_detected": multi["detected"],
                "multi_time_witness": multi["witness"],
            "end_to_end_detected": pair in candidate_union and
            (result["detected"] or first_window_embedding_detected or multi["detected"]),
            })
    negatives = []
    candidate_negative_pool = []
    for qi, query in enumerate(query_records):
        for di in range(len(decoy_records)):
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
        for di in range(len(decoy_records)):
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
            result = first_window_hits(query_hashes[qi], decoy_hashes[di]) \
                if di in first_window_indices and query_hashes[qi] is not None else None
            query = query_records[qi]
            target = decoy_records[di]
            query_multi_valid = qi in query_multitime_valid_indices
            target_multi_valid = di in multitime_valid_indices
            if query_multi_valid and target_multi_valid:
                multi = strict_increasing_triple(
                    query["multitime_pts"], target["multitime_pts"],
                    np.asarray(query["multitime_hashes"], dtype="<u8"),
                    np.asarray(target["multitime_signature"], dtype="<u8"))
            else:
                multi = {"detected": False, "witness": None}
            negatives.append({
                "control_group": label,
                "query_id": query_records[qi]["sample_id"],
                "left_ancestor": query_records[qi]["ancestor_id"],
                "target_id": decoy_records[di]["sample_id"],
                "right_ancestor": decoy_records[di]["ancestor_id"],
                "target_split": decoy_records[di]["split"],
                "target_role": decoy_records[di]["role"],
                "first_window_evaluable": result is not None,
                "multitime_evaluable": query_multi_valid and target_multi_valid,
                "multi_time_detected": multi["detected"],
                "multi_time_witness": multi["witness"],
                **(result or {
                    "hit_count": None, "shift": None,
                    "matched_frames": [], "detected": False,
                }),
            })
    review_root = RUN / "blind-review"
    review_root.mkdir(exist_ok=False)
    review_rows = []
    review_key = []
    decoy_source_path = {row["sample_id"]: row["path"] for _, row in decoys}
    hard_sheet_failures = []
    for number, (qi, di) in enumerate(hard_pairs, 1):
        query_id = query_records[qi]["sample_id"]
        current_id = decoy_records[di]["sample_id"]
        path = review_root / f"hard-negative-{number:04d}.jpg"
        try:
            digest = contact_sheet(n3_rows[qi]["path"], decoy_source_path[current_id], path,
                                   f"Blind B8 hard negative {number:04d}")
            sheet_failure = None
        except Exception as error:
            digest = None
            sheet_failure = repr(error)
            hard_sheet_failures.append({
                "pair_id": hashlib.sha256(
                    f"B8-review-pair-v1|{query_id}|{current_id}".encode()
                ).hexdigest(),
                "reason": sheet_failure,
            })
        opaque_pair_id = hashlib.sha256(
            f"B8-review-pair-v1|{query_id}|{current_id}".encode()
        ).hexdigest()
        review_rows.append({
            "kind": "candidate-union-hard-negative",
            "pair_id": opaque_pair_id,
            "contact_sheet": str(path.relative_to(RUN)) if digest else "",
            "contact_sheet_sha256": digest,
            "render_failure": sheet_failure or "",
            "visual_decision": "",
            "reason": "",
        })
        review_key.append({
            "pair_id": opaque_pair_id,
            "left_sample": query_id,
            "right_sample": current_id,
            "left_role": query_records[qi]["source_role"],
            "right_role": decoy_records[di]["role"],
            "right_split": decoy_records[di]["split"],
            "left_path": n3_rows[qi]["path"],
            "right_path": decoy_source_path[current_id],
        })
        if number % 25 == 0:
            free_now, run_now = guard_resources()
            if free_now < 40 * (1 << 30) or run_now > (1 << 30):
                raise RuntimeError("B8 resource stop threshold reached during contact-sheet rendering")
    import csv
    with (review_root / "hard-negative-review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review_rows[0]) if review_rows else
                                ["kind", "pair_id", "contact_sheet", "contact_sheet_sha256",
                                 "visual_decision", "reason"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(review_rows)
    review_key_path = truth_root / "hard-negative-answer-key.json"
    write_json(review_key_path, {"pairs": review_key})
    review_key_path.chmod(0o600)

    old = old_screen
    regression = b7_regression_audit(n3, current, qualifications, old_screen)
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
    external_negatives_evaluable = [
        item for item in external_negatives if item["multitime_evaluable"]
    ]
    negative_interval, negative_queries = query_cluster_interval(
        external_negatives_evaluable, 202612178
    )
    report = {
        "status": "pilot_completed",
        "run_id": "b8_screen_replay_v1/attempt-04",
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
            "frozen_asset_sha256": asset_hashes,
            "frozen_library_denominators": library_denominators,
            "b7_missing_signature_recheck": failure_recheck,
            "b7_missing_signature_recheck_count": len(failure_recheck),
            "n3_query_ancestors_selected": len(query_records),
            "n3_queries_with_valid_multitime_signatures": len(query_multitime_valid_indices),
            "n3_sources": dict(Counter(row["source_role"] for row in query_records)),
            "current_decoys": len(decoy_records),
            "current_decoys_with_first_window_signatures": len(first_window_indices),
            "current_decoys_with_valid_multitime_signatures": len(multitime_valid_indices),
            "current_decoy_first_window_signature_failures": len(decoy_records) - len(first_window_indices),
            "current_decoy_multitime_signature_failures": len(decoy_records) - len(multitime_valid_indices),
            "decoys_by_split": dict(Counter(row["split"] for row in decoy_records)),
            "decoys_by_role": dict(Counter(row["role"] for row in decoy_records)),
            "positive_strata_attempted": dict(Counter(item["stratum"] for item in positives)),
            "positive_strata_constructed": dict(Counter(item["stratum"] for item in positives if item["construction_completed"])),
            "positive_strata_failed": dict(Counter(item["stratum"] for item in positives if not item["construction_completed"])),
            "first_window_hash_health": {
                "n3_queries": hash_health(query_records, "first_window_hashes"),
                "current_decoys": hash_health(decoy_records, "signature"),
                "synthetic_n3_pipeline": hash_health(
                    [{"signature": item.get("n3_signature")} for item in positives
                     if item["construction_completed"]], "signature"
                ),
                "synthetic_b4_pipeline": hash_health(
                    [{"signature": item.get("b4_signature")} for item in positives
                     if item["construction_completed"]], "signature"
                ),
            },
            "multitime_signature_failures": {
                "n3_queries": dict(Counter(
                    failure for row in query_records for failure in row["multitime_failures"]
                )),
                "current_decoys": dict(Counter(
                    failure for row in decoy_records for failure in row["multitime_failures"]
                )),
                "constructed_controls": dict(Counter(
                    failure for row in positives if row["construction_completed"]
                    for failure in row["multitime_failures"]
                )),
            },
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
            "pilot_candidate_routes": {
                name: len(pairs) for name, pairs in candidate_routes.items()
            },
            "pilot_candidate_route_denominators": {
                "queries": len(query_records),
                "current_targets_with_first_window_signatures": len(first_window_indices),
                "current_targets_with_valid_multitime_signatures": len(multitime_valid_indices),
                "current_embedding_targets": len(decoys),
                "synthetic_embedding_targets": len(synthetic_target_record),
                "pilot_top50_target_library": len(decoys) + len(synthetic_target_record),
                "pilot_top50_emitted_pairs": expected_top50_pairs,
                "full_library_top50_expected_pairs": 978000,
                "synthetic_targets": len(variant_targets),
                "synthetic_target_pairs_for_embedding": len(query_records) * len(variant_targets),
                "synthetic_target_pairs_for_first_window": len(query_records) * len(variant_targets),
            },
            "pilot_candidate_union_independent_rebuild": True,
            "blind_candidate_artifacts": {
                "input_sha256": sha(candidate_input_path),
                "output_sha256": sha(candidate_output_path),
                "truth_map_sha256": sha(truth_path),
                "candidate_generator_sha256": sha(candidate_script),
                "independent_verifier_sha256": sha(Path(__file__).resolve().with_name("b8_screen_verify.py")),
            },
            "synthetic_embedding_route_counts": {
                "cosine_ge_0.985": sum(
                    target_id in synthetic_target_record
                    for _, target_id in candidate_routes["first_window_embedding"]
                ),
                "constructed_target_count": len(synthetic_target_record),
            },
            "pilot_direct_lineage_pairs": len(direct_lineage_pairs),
            "pilot_direct_media_sha_pairs": len(direct_media_sha_pairs),
            "negative_counts": dict(Counter(item["control_group"] for item in negatives)),
            "negative_flags": dict(Counter(item["control_group"] for item in negatives if item["multi_time_detected"])),
            "external_negative_multitime_flag_rate": (
                sum(item["multi_time_detected"] for item in external_negatives_evaluable) /
                len(external_negatives_evaluable) if external_negatives_evaluable else None),
            "external_negative_attempted_n": len(external_negatives),
            "external_negative_evaluable_n": len(external_negatives_evaluable),
            "external_negative_unavailable_n": (
                len(external_negatives) - len(external_negatives_evaluable)
            ),
            "external_negative_query_cluster_bootstrap_95": negative_interval,
            "external_negative_effective_query_ancestors": negative_queries,
            "external_negative_effective_target_ancestors": len({item["right_ancestor"] for item in external_negatives}),
            "hard_negative_pool_available": len(candidate_negative_pool),
            "external_negative_pool_available": len(all_pairs),
            "hard_negative_blind_review_sheets": len(review_rows),
            "hard_negative_contact_sheet_failures": hard_sheet_failures,
            "hard_negative_review_manifest": "blind-review/hard-negative-review.csv",
            "hard_negative_answer_key_sha256": sha(review_key_path),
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
            and len(external_negatives_evaluable) == 200
            and sum(row["multi_time_detected"] for row in external_negatives_evaluable) <= 2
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
