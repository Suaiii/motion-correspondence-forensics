"""Blind, read-only qualification audit for the N3 scaled temporal checkpoint."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from fractions import Fraction
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np

ROOT = Path("/root/autodl-tmp/cvpr27")
N3 = ROOT / "runs/r016_training_20261201/n3"
OLD = ROOT / "runs/r016_temporal_20261210/independent_long_seed17_v1"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
B4 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1"
B4_ARCHIVE = B4 / "export-5b63131/evidence/B4_RECEIPT.json"
B4_CONFIG = B4 / "research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json"
TRAINER = B4 / "frozen-trainer"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
SCALED_RECEIPT_SHA = "aacc72a5410595addbf9b629c1d3c67543566b9c79520b0dfe8f5a9fe21ae292"
N3_TEMPORAL_SHA = "6d9f69823ef7242d7d983f32268b2c9a9bc4dfc0cfa233b036aad83e0111e3dc"
N3_MODEL_SHA = "999a7c3e755009167e4d7d4abd288f917dcb29b092a8fab55abfe02ebd00b9c8"
B4_TEMPORAL_SHA = "8b6162e8be12fc1d3bf91bec086fe5883f7f3a03479730f734b5d78513c1dd60"
B4_MODEL_SHA = "9ced3fefb69084ed5edc58469c443ae20a84acb3cb4377a65521f1340f415d9a"
B4_RECIPE_SHA = "d9299f61404754ba323307066646a0839ffc3a17c750aa26c6df4956c3863462"
N3_MANIFEST_SHA = "0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838"
N3_FEATURES_SHA = "5b0998a8dacd7fde618fb72d9472c2b85dbb3aed9dd35c8c913af2c9f9ff06d9"
SCALED_SHA = "6c552480dd5621f0c87ecbde5d423243dac37945dab28b5203712cbfc60649a4"
CURRENT_SHA = "bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7"
PANELS = {
    "989": ("runs/snn_ab_20261213_v1/checks/b_readout_panels_20261213_v1/dev989_indices.npy",
            "6f91311fd097ebd5d4b0567eaa805db52e639dce58ebf3c574a152409bf7cb9d"),
    "993": ("runs/snn_ab_20261213_v1/checks/b_readout_panels_20261213_v1/dev993_indices.npy",
            "1db4402cf0aefa187b9ee385727c583b633af7508e633f81ed94b9b849bed298"),
}
PREFLIGHT_SHA = "142d300a7944bb32f8018b93d778dbcaf35ab4e2cde9911ddf3fbba10be6e0a8"
B7_CONFIG_SHA = "f7f4f7e21eb1610f6ec6988885fa8fe74b25855ac9b05844757ed673fe847bca"
REGISTERED_B6_COMMIT = "18a632569a68724813573f4cbc3bb9241e69364d"
B6_RUN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b6_frozen_transfer_probe_v1"
BYTE_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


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
    return {token.removeprefix("youtube:") for token in tokens if token}


def verify_fixed_assets(out, run_commit):
    import torch

    manifest = N3 / "manifest.jsonl"
    features_path = N3 / "features.pt"
    weight_path = OLD / "scaled/scaled.pt"
    weight_receipt_path = OLD / "scaled/scaled.json"
    require(sha(manifest) == N3_MANIFEST_SHA, "N3 manifest identity changed")
    require(sha(features_path) == N3_FEATURES_SHA, "N3 feature cache identity changed")
    require(sha(weight_path) == SCALED_SHA, "N3 scaled checkpoint identity changed")
    require(sha(weight_receipt_path) == SCALED_RECEIPT_SHA, "N3 scaled training receipt changed")
    require(sha(OLD / "train_temporal.py") == N3_TEMPORAL_SHA and
            sha(OLD / "model.py") == N3_MODEL_SHA, "N3 constructor source changed")
    require(sha(TRAINER / "train_temporal.py") == B4_TEMPORAL_SHA and
            sha(TRAINER / "model.py") == B4_MODEL_SHA, "B4 constructor source changed")
    require(sha(TRAINER / "OVERNIGHT_TRAIN_CONFIG_20261213.json") == B4_RECIPE_SHA,
            "B4 training recipe changed")
    require(sha(B4_CONFIG) == "131140ff005b8bb8a7f1f6893de21e992f2aba83a8d6a30a81022d19a5957089",
            "B4 configuration file changed")
    require(sha(B4_ARCHIVE) == "6ce03ffaae3597427b3e8058f3a0b6880165b8b6e0e85c0db239659348e9a8d5",
            "B4 exported receipt changed")
    require(sha(PUBLIC) == PUBLIC_SHA, "Shared public tool identity changed")
    require((out / "commit").read_text().strip() == run_commit, "B7 run commit changed")
    receipt = json.loads((B6_RUN / "evidence/B6_RECEIPT.json").read_text())
    require(receipt["commit"] == REGISTERED_B6_COMMIT, "B6 registered commit mismatch")
    free_bytes = shutil.disk_usage(ROOT).free
    require(free_bytes >= 40 * (1 << 30), "Cloud free space below stop line")
    require(sha(out / "B7_CONFIG.json") == B7_CONFIG_SHA, "B7 config identity changed")

    manifest_rows = read_jsonl(manifest)
    n3 = torch.load(features_path, map_location="cpu", mmap=True, weights_only=True)
    require(len(manifest_rows) == len(n3["rows"]) == 38044, "N3 metadata rows changed")
    fields = ("sample_id", "ancestor_id", "split", "label", "expected_sha256")
    require(all(all(left[key] == right[key] for key in fields)
                for left, right in zip(manifest_rows, n3["rows"], strict=True)),
            "N3 manifest/cache row association changed")
    n3_train = [row for row in manifest_rows if row["split"] == "train"]
    require(len(n3_train) == 19560 and len({row["ancestor_id"] for row in n3_train}) == 19560,
            "N3 training denominator changed")
    require(Counter(row["real_source"] or row["generator"] for row in n3_train) ==
            {"kinetics400": 9780, "pika": 9780}, "N3 role/source counts changed")
    require(all(row["sampling_policy"] == "matched_3fps" and row["label"] == int(row["generator"] is not None)
                for row in n3_train), "N3 sampling or labels changed")
    n3_cache_train = [row for row in n3["rows"] if row["split"] == "train"]
    require(len(n3_cache_train) == 19560, "N3 feature train rows changed")
    counts = Counter(len(set(map(Fraction, row["pts_seconds"]))) for row in n3_cache_train)
    require(counts == {4: 19560}, "N3 distinct PTS exposure changed")

    current = torch.load(CURRENT, map_location="cpu", mmap=True, weights_only=True)
    require(sha(CURRENT) == CURRENT_SHA, "Current frozen cache changed")
    current_rows = [row for row in current["rows"] if row["split"] in
                    ("train", "calibration", "development_test")]
    require(len(current_rows) == 4597, "Current frozen row count changed")
    ancestors = Counter(row["split"] for row in current_rows)
    require(ancestors == {"development_test": 3000, "train": 1197, "calibration": 400},
            "Current frozen split denominator changed")
    for panel, (relative, expected_sha) in PANELS.items():
        path = ROOT / relative
        require(sha(path) == expected_sha, f"Frozen {panel} index hash changed")
    panel_indices = {panel: np.load(ROOT / relative, allow_pickle=False)
                     for panel, (relative, _) in PANELS.items()}
    require(panel_indices["989"].shape == (2967,) and panel_indices["993"].shape == (2979,),
            "Frozen development panel lengths changed")
    require(set(panel_indices["989"].tolist()) <= set(panel_indices["993"].tolist()),
            "989 is no longer nested within 993")
    require(all(0 <= index < len(current_rows) for array in panel_indices.values()
                for index in array.tolist()), "Panel row index out of range")
    development_indices = {index for index, row in enumerate(current["rows"])
                           if row["split"] == "development_test"}
    require(all(set(array.tolist()) <= development_indices for array in panel_indices.values()),
            "Panel references a non-development row")
    for panel, indices in panel_indices.items():
        rows = [current["rows"][int(index)] for index in indices]
        require(len({row["ancestor_id"] for row in rows}) == int(panel),
                f"{panel} ancestor count changed")
        role_counts = Counter(row.get("archive_role") or row.get("generator") or "real" for row in rows)
        require(role_counts == {"real": int(panel), "HunyuanVideo": int(panel), "Wan2.1": int(panel)},
                f"{panel} role coverage changed")
        require(all(row["label"] == int((row.get("archive_role") or row.get("generator")) not in
                                        (None, "real")) for row in rows),
                f"{panel} labels changed")
    b4_archive = json.loads(B4_ARCHIVE.read_text())
    require(b4_archive["config_sha256"] == "131140ff005b8bb8a7f1f6893de21e992f2aba83a8d6a30a81022d19a5957089",
            "B4 configuration identity changed")

    # Join all existing source lineage fields first, then exact media hashes.
    lineage_fields = ("sample_id", "ancestor_id", "source_video_id", "dataset_member",
                      "official_member", "original_sha256", "source_sha256", "expected_sha256")
    n3_keys = {field: set() for field in lineage_fields}
    for row in n3_train:
        for field in lineage_fields:
            value = row.get(field)
            if value:
                n3_keys[field].add(str(value))
    current_keys = {field: set() for field in lineage_fields}
    for row in current_rows:
        for field in lineage_fields:
            value = row.get(field)
            if value:
                current_keys[field].add(str(value))
    overlaps = {field: len(n3_keys[field] & current_keys[field]) for field in lineage_fields}
    require(overlaps["expected_sha256"] == 0, "Exact N3/current media collision found")
    n3_lineage = set().union(*(lineage_tokens(row) for row in n3_train))
    current_lineage = set().union(*(lineage_tokens(row) for row in current_rows))
    lineage_overlap = sorted(n3_lineage & current_lineage)

    scaled_record = json.loads(weight_receipt_path.read_text())
    require(scaled_record["arm"] == "scaled" and scaled_record["cache_sha256"] == N3_FEATURES_SHA and
            scaled_record["train_n"] == 19560 and scaled_record["scale"] == 2.0 and
            scaled_record["updates"] == 3060, "N3 scaled training receipt changed")
    result = {
        "status": "fixed_assets_verified",
        "run_commit": run_commit,
        "n3": {
            "manifest_sha256": sha(manifest), "features_sha256": sha(features_path),
            "ancestors": len(n3_train), "roles": dict(Counter(row["real_source"] or row["generator"] for row in n3_train)),
            "unique_ids": len({row["sample_id"] for row in n3_train}),
            "unique_ancestors": len({row["ancestor_id"] for row in n3_train}),
            "unique_expected_sha": len({row["expected_sha256"] for row in n3_train}),
            "distinct_pts": dict(counts), "sampling": "matched_3fps",
        },
        "current": {"rows": len(current_rows), "splits": dict(ancestors),
                    "cache_sha256": sha(CURRENT),
                    "panels": {panel: {"path": relative, "sha256": sha(ROOT / relative)}
                               for panel, (relative, _) in PANELS.items()}},
        "lineage_overlaps": overlaps,
        "lineage_token_overlap_count": len(lineage_overlap),
        "lineage_token_overlap_sample": lineage_overlap[:100],
        "cloud_free_bytes": free_bytes,
        "initialization": {
            "path": str(weight_path.relative_to(ROOT)), "sha256": sha(weight_path),
            "receipt_sha256": sha(weight_receipt_path), "training_rows": scaled_record["train_n"],
            "updates": scaled_record["updates"], "scale": scaled_record["scale"],
            "source_cache_sha256": scaled_record["cache_sha256"],
        },
    }
    dump(out / "fixed-assets.json", result)
    return n3, current


def phash64(rgb):
    from PIL import Image

    gray = Image.fromarray(rgb).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    values = np.asarray(gray, dtype=np.float64)
    x = np.arange(32)
    basis = np.cos(np.pi / 32 * (x[None, :] + 0.5) * x[:, None])
    coeff = basis[:8] @ values @ basis[:8].T
    flat = coeff.ravel()
    threshold = np.median(flat[1:])
    return int.from_bytes(np.packbits(flat > threshold).tobytes(), "big")


def frame_hashes(rgb):
    from PIL import Image

    image = Image.fromarray(rgb).convert("L")
    crops = (image.resize((160, 96), Image.Resampling.LANCZOS),
             image.crop((16, 10, 144, 86)).resize((160, 96), Image.Resampling.LANCZOS))
    signatures = []
    for crop in crops:
        signatures.append(phash64(np.asarray(crop)))
        small = np.asarray(crop.resize((9, 8), Image.Resampling.LANCZOS))
        signatures.append(int.from_bytes(np.packbits((small[:, :-1] > small[:, 1:]).ravel()).tobytes(), "big"))
    return signatures


def sample_signature(row):
    import av

    path = Path(row["path"])
    pts = []
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        duration = None
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration / av.time_base)
        if not duration or duration <= 0:
            raise ValueError("missing usable video duration")
        requested = sorted(set([x for x in (0., 1/3, 2/3, 1., 2., 3., 4., 6., 8., 12., 16., 24., 32.)
                                if x < duration] +
                               [duration * p for p in (.1, .3, .5, .7, .9)]))
        if not requested:
            raise ValueError("no sample times")
        cursor = 0
        selected_pts, hashes = [], []
        start_pts = None
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            timestamp = float(frame.pts * frame.time_base)
            if start_pts is None:
                start_pts = timestamp
            relative = timestamp - start_pts
            while cursor < len(requested) and relative >= requested[cursor]:
                rgb = frame.to_ndarray(format="rgb24")
                selected_pts.append(relative)
                hashes.append(frame_hashes(rgb))
                cursor += 1
            if cursor == len(requested):
                break
    if len(hashes) < 3:
        raise ValueError("fewer than three distinct sampled timestamps")
    dedup_pts, dedup_hashes = [], []
    for timestamp, value in zip(selected_pts, hashes, strict=True):
        if not dedup_pts or timestamp > dedup_pts[-1]:
            dedup_pts.append(timestamp)
            dedup_hashes.append(value)
    return np.asarray(dedup_pts), np.asarray(dedup_hashes, dtype=np.uint64)


def hamming64(left, right):
    return (int(left) ^ int(right)).bit_count()


def contact_sheet(left_row, right_row, destination, label):
    import av
    from PIL import Image, ImageDraw

    if Path(destination).is_file():
        return sha(destination)
    tiles = []
    for row in (left_row, right_row):
        with av.open(row["path"]) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else \
                float(container.duration / av.time_base)
            targets = [0.0, duration * .5, max(0.0, duration - .1)]
            frames, cursor, start_pts = [], 0, None
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    continue
                timestamp = float(frame.pts * frame.time_base)
                if start_pts is None:
                    start_pts = timestamp
                relative = timestamp - start_pts
                while cursor < len(targets) and relative >= targets[cursor]:
                    image = frame.reformat(width=192, height=108, format="rgb24").to_ndarray()
                    frames.append(Image.fromarray(image))
                    cursor += 1
                if cursor == len(targets):
                    break
        if not frames:
            raise ValueError(f"Could not render review sheet: {row['sample_id']}")
        tiles.extend(frames)
    sheet = Image.new("RGB", (576, 252), "black")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 2), label[:90], fill="white")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % 3) * 192, 18 + (index // 3) * 108))
    sheet.save(destination, format="JPEG", quality=84, optimize=True)
    return sha(destination)


def ordered_offset_matches(left_pts, left_hash, right_pts, right_hash, max_distance=8):
    offsets = np.round((left_pts[:, None] - right_pts[None, :]) * 2) / 2
    left_bits = left_hash[:, None, :]
    right_bits = right_hash[None, :, :]
    xor = (left_bits ^ right_bits).view(np.uint8).reshape(len(left_pts), len(right_pts), 4, 8)
    distances = BYTE_POPCOUNT[xor].sum(axis=-1)
    hit_pairs = np.any(distances <= max_distance, axis=2)
    best, best_offset = 0, None
    for offset in np.unique(offsets[hit_pairs]):
        pairs = np.argwhere(hit_pairs & (offsets == offset))
        if len(pairs) < 3:
            continue
        left_times = left_pts[pairs[:, 0]]
        right_times = right_pts[pairs[:, 1]]
        if left_times.max() - left_times.min() > 1.5 or right_times.max() - right_times.min() > 1.5:
            continue
        observed_offsets = left_times - right_times
        if observed_offsets.max() - observed_offsets.min() > .5:
            continue
        if len(pairs) > best:
            best, best_offset = len(pairs), float(offset)
    return best, best_offset


def content_screen(out, n3, current):
    n3_original = {}
    for index, row in enumerate(n3["rows"]):
        if row["split"] == "train" and row.get("condition") == "original":
            n3_original[row["sample_id"]] = (index, row)
    require(len(n3_original) == 19560, "N3 original train feature rows missing")
    n3_vectors = np.stack([n3["video"][idx].numpy() for idx, _ in n3_original.values()]).astype(np.float32)
    n3_ids = list(n3_original)
    n3_rows = [n3_original[key][1] for key in n3_ids]
    current_indices = [i for i, row in enumerate(current["rows"])
                       if row["split"] in ("train", "calibration", "development_test")]
    current_rows = [current["rows"][i] for i in current_indices]
    current_vectors = current["video"][current_indices].numpy().astype(np.float32)
    current_vectors /= np.maximum(np.linalg.norm(current_vectors, axis=1, keepdims=True), 1e-12)
    n3_vectors /= np.maximum(np.linalg.norm(n3_vectors, axis=1, keepdims=True), 1e-12)
    top_k = 50
    embedding_candidates = set()
    embedding_scores = {}
    for start in range(0, len(n3_vectors), 128):
        scores = n3_vectors[start:start + 128] @ current_vectors.T
        local = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
        for offset, indices in enumerate(local):
            query = start + offset
            for target_index in indices:
                target_index = int(target_index)
                similarity = float(scores[offset, target_index])
                if similarity >= .8:
                    embedding_candidates.add((query, target_index))
                    embedding_scores[query, target_index] = similarity
    # Hash/source identities are included even when embedding retrieval misses them.
    current_lookup = defaultdict(list)
    for index, row in enumerate(current_rows):
        for field in ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                      "original_sha256", "source_sha256", "dataset_member"):
            if row.get(field):
                current_lookup[(field, str(row[field]))].append(index)
    direct = set()
    for qi, row in enumerate(n3_rows):
        for field in ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                      "original_sha256", "source_sha256", "dataset_member"):
            value = row.get(field)
            if value is not None:
                direct.update((qi, ci) for ci in current_lookup.get((field, str(value)), ()))
    candidate_pairs = set(direct)
    all_rows = [(f"N3/{sample_id}", row) for sample_id, row in zip(n3_ids, n3_rows, strict=True)]
    all_rows.extend((f"B4/{row['sample_id']}", row) for row in current_rows)

    def safe_signature(item):
        key, row = item
        try:
            return key, sample_signature(row), None
        except Exception as error:
            return key, None, repr(error)

    signature_path = out / "multitime-signatures.jsonl"
    cache = {}
    failures = []
    if signature_path.exists():
        with signature_path.open() as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = record["key"]
                if record.get("error"):
                    failures.append({"key": key, "error": record["error"]})
                else:
                    cache[key] = (np.asarray(record["pts"], dtype=np.float64),
                                  np.asarray(record["hashes"], dtype=np.uint64))
    failed_keys = {row["key"] for row in failures}
    pending = [(key, row) for key, row in all_rows if key not in cache and key not in failed_keys]
    with signature_path.open("a") as stream, ThreadPoolExecutor(max_workers=4) as pool:
        for ordinal, (key, signature, error) in enumerate(
                pool.map(safe_signature, pending, chunksize=4), 1):
            if error:
                failures.append({"key": key, "error": error})
                record = {"key": key, "error": error}
            else:
                cache[key] = signature
                record = {"key": key, "pts": signature[0].tolist(), "hashes": signature[1].tolist()}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            if ordinal % 64 == 0:
                stream.flush()
        stream.flush()

    # Exhaustively compare first-window hashes while counting the N3 duplicated
    # PTS positions only once. This is 19,560 x 4,597 source pairs.
    current_hashes = [
        cache.get(f"B4/{row['sample_id']}", (np.array([]), np.empty((0, 4), dtype=np.uint64)))[1]
        for row in current_rows
    ]
    max_current_times = max((len(value) for value in current_hashes), default=0)
    current_first = np.zeros((len(current_hashes), max_current_times, 4), dtype=np.uint64)
    current_lengths = np.asarray([len(value) for value in current_hashes], dtype=np.int16)
    for index, value in enumerate(current_hashes):
        current_first[index, :len(value)] = value
    first_window_hits = set()
    for qi, sample_id in enumerate(n3_ids):
        left = cache.get(f"N3/{sample_id}")
        if left is None:
            continue
        left_hash = left[1][:4]
        if len(left_hash) < 3:
            continue
        best = np.zeros(len(current_rows), dtype=np.uint8)
        for shift in (-1, 0, 1):
            left_start = max(shift, 0)
            right_start = max(-shift, 0)
            length = min(len(left_hash) - left_start, max_current_times - right_start)
            if length < 3:
                continue
            valid = current_lengths >= right_start + length
            valid_indices = np.flatnonzero(valid)
            if len(valid_indices) == 0:
                continue
            left_slice = left_hash[left_start:left_start + length]
            right_slice = current_first[valid_indices, right_start:right_start + length, :]
            xor = left_slice[None, :, :] ^ right_slice
            octets = xor.view(np.uint8).reshape(len(valid_indices), length, 4, 8)
            distances = BYTE_POPCOUNT[octets].sum(axis=-1)
            matched_frames = np.any(distances <= 8, axis=-1).sum(axis=-1).astype(np.uint8)
            best[valid_indices] = np.maximum(best[valid_indices], matched_frames)
        first_window_hits.update((qi, int(ci)) for ci in np.flatnonzero(best >= 3))
    candidate_pairs.update(first_window_hits)
    candidate_pairs.update(embedding_candidates)

    matches = []
    contacts = out / "contacts"
    contacts.mkdir(exist_ok=True)
    for qi, ci in sorted(candidate_pairs):
        left = cache.get(f"N3/{n3_ids[qi]}")
        right = cache.get(f"B4/{current_rows[ci]['sample_id']}")
        if left is None or right is None:
            continue
        count, offset = ordered_offset_matches(*left, *right)
        similarity = embedding_scores.get((qi, ci), float(np.dot(n3_vectors[qi], current_vectors[ci])))
        if count >= 3 or similarity >= .985 or (qi, ci) in direct:
            contact_path = contacts / f"pair-{len(matches) + 1:06d}.jpg"
            contact_sha = contact_sheet(n3_rows[qi], current_rows[ci], contact_path,
                                        f"N3 {n3_ids[qi]} | B4 {current_rows[ci]['sample_id']}")
            evidence = {
                "n3_sample": n3_ids[qi], "n3_ancestor": n3_rows[qi]["ancestor_id"],
                "current_sample": current_rows[ci]["sample_id"],
                "current_ancestor": current_rows[ci]["ancestor_id"],
                "current_split": current_rows[ci]["split"], "roles": [
                    n3_rows[qi].get("real_source") or n3_rows[qi].get("generator"),
                    current_rows[ci].get("archive_role") or current_rows[ci].get("generator") or "real"],
                "multitime_matches": count, "offset_seconds": offset,
                "xclip_cosine": similarity, "direct_identity_or_sha": (qi, ci) in direct,
                "contact_sheet": str(contact_path.relative_to(out)),
                "contact_sheet_sha256": contact_sha,
            }
            matches.append(evidence)
            if len(matches) % 50 == 0:
                dump(out / "screen-candidates.partial.json", {
                    "candidate_pairs_from_embedding_top50_or_direct": len(candidate_pairs),
                    "embedding_candidates_at_cosine_ge_0_8": len(embedding_candidates),
                    "positive_candidates": matches,
                    "decode_failures": failures,
                })
            run_bytes = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
            require(run_bytes <= (1 << 30), "B7 run exceeded its 1 GiB allowance; stop")
    negatives = []
    rng = np.random.default_rng(202612167)
    while len(negatives) < 200:
        qi = int(rng.integers(len(n3_rows)))
        ci = int(rng.integers(len(current_rows)))
        if (qi, ci) in candidate_pairs:
            continue
        left = cache.get(f"N3/{n3_ids[qi]}")
        right = cache.get(f"B4/{current_rows[ci]['sample_id']}")
        if left is None or right is None:
            continue
        count, offset = ordered_offset_matches(*left, *right)
        contact_path = contacts / f"negative-{len(negatives) + 1:04d}.jpg"
        contact_sha = contact_sheet(n3_rows[qi], current_rows[ci], contact_path,
                                    f"Random control N3 {n3_ids[qi]} | B4 {current_rows[ci]['sample_id']}")
        negatives.append({"n3_sample": n3_ids[qi], "current_sample": current_rows[ci]["sample_id"],
                          "multitime_matches": count, "offset_seconds": offset,
                          "contact_sheet": str(contact_path.relative_to(out)),
                          "contact_sheet_sha256": contact_sha})
    # Reuse B1's six independently confirmed calibration/development shot pairs
    # to test whether the frozen multi-time hash rule sees known offset/re-encode cases.
    b1_review = json.loads((ROOT / "runs/snn_ab_20261213_v1/opt_b/b1_dev996_20261213_v2/content-candidates.json").read_text())
    b1_receipt = json.loads((ROOT / "runs/snn_ab_20261213_v1/opt_b/b1_dev996_20261213_v2/content-screen.json").read_text())
    confirmed_numbers = set(b1_receipt["confirmed_calibration_development"]["candidate_numbers"])
    id_to_current = {row["sample_id"]: (index, row) for index, row in enumerate(current_rows)}
    positive_controls = []
    for entry in b1_review["candidates"]:
        if entry["number"] not in confirmed_numbers:
            continue
        left_index, left_row = id_to_current[entry["samples"][0]]
        right_index, right_row = id_to_current[entry["samples"][1]]
        left = cache.get(f"B4/{left_row['sample_id']}")
        right = cache.get(f"B4/{right_row['sample_id']}")
        if left is None or right is None:
            count, offset = 0, None
        else:
            count, offset = ordered_offset_matches(*left, *right)
        contact_path = contacts / f"positive-{entry['number']:04d}.jpg"
        contact_sha = contact_sheet(left_row, right_row, contact_path,
                                    f"Known positive {entry['number']} {entry['samples'][0]} | {entry['samples'][1]}")
        positive_controls.append({"candidate_number": entry["number"], "samples": entry["samples"],
                                  "hash_hits": entry["hash_hits"], "xclip_cosine": entry["cosine"],
                                  "multitime_matches": count, "offset_seconds": offset,
                                  "contact_sheet": str(contact_path.relative_to(out)),
                                  "contact_sheet_sha256": contact_sha})
    negative_detected = sum(item["multitime_matches"] >= 3 for item in negatives)
    positive_detected = sum(item["multitime_matches"] >= 3 for item in positive_controls)
    positive_recall = positive_detected / len(positive_controls) if positive_controls else 0.
    negative_rate = negative_detected / len(negatives) if negatives else 1.
    screen_record = {
        "candidate_pairs_from_embedding_top50_or_direct": len(candidate_pairs),
        "embedding_candidates_at_cosine_ge_0_8": len(embedding_candidates),
        "exhaustive_first_window_pairs_compared": len(n3_rows) * len(current_rows),
        "n3_rows": len(n3_rows), "current_rows": len(current_rows),
        "pairs_compared_multitime": len(candidate_pairs),
        "decoded_unique_videos": len(cache), "decode_failures": failures,
        "positive_candidates": matches, "negative_control_pairs": negatives,
        "known_positive_controls": positive_controls,
        "positive_control_recall": positive_recall,
        "negative_control_flagged": negative_detected,
        "negative_control_flag_rate": negative_rate,
        "screen_controls_pass": positive_recall >= .8 and negative_rate <= .01,
        "note": "Candidate retrieval uses frozen X-CLIP top-50 plus direct identity/metadata joins; visual negative findings are limited by retrieval recall.",
    }
    dump(out / "screen-candidates.json", screen_record)
    (out / "screen-candidates.partial.json").unlink(missing_ok=True)
    review_path = out / "manual-review.csv"
    with review_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("kind", "candidate", "left_sample", "right_sample", "left_split",
                         "right_split", "multitime_matches", "xclip_cosine", "contact_sheet",
                         "visual_decision", "reason"))
        for index, item in enumerate(matches, 1):
            writer.writerow(("screen-hit", index, item["n3_sample"], item["current_sample"],
                             "train", item["current_split"], item["multitime_matches"],
                             item["xclip_cosine"], item["contact_sheet"], "", ""))
        for item in positive_controls:
            writer.writerow(("known-positive", item["candidate_number"], *item["samples"],
                             "calibration", "development_test", item["multitime_matches"],
                             item["xclip_cosine"], item["contact_sheet"], "", ""))
        for index, item in enumerate(negatives, 1):
            writer.writerow(("random-negative-control", index, item["n3_sample"],
                             item["current_sample"], "train", "mixed-current",
                             item["multitime_matches"], "", item["contact_sheet"], "", ""))
    return matches


def selftest():
    left_pts = np.array([0., .33, .67, 1.])
    right_pts = left_pts + 1
    generator = np.random.default_rng(5)
    hashes = generator.integers(0, 2**64, size=(4, 4), dtype=np.uint64)
    positive, offset = ordered_offset_matches(left_pts, hashes, right_pts, hashes)
    require(positive >= 4 and offset is not None, "Known shifted-positive logic failed")
    corrupted = hashes.copy()
    mask = np.uint64(sum(1 << bit for bit in range(9)))
    corrupted[1:, :] ^= mask
    negative, _ = ordered_offset_matches(left_pts, hashes, right_pts, corrupted)
    require(negative < 4, "Corrupted-negative logic failed")
    left = {"sample_id": "youtube:abcdefghijk", "path": "/n3/abcdefghijk_001.mp4"}
    right = {"sample_id": "aigvdb:abcdefghijk:segment", "path": "/b4/abcdefghijk_4.mp4"}
    require("abcdefghijk" in lineage_tokens(left) & lineage_tokens(right),
            "Source-video ID join logic failed")
    return {"status": "passed", "positive_shift_pairs": positive,
            "corrupted_shift_pairs": negative, "source_video_join": True}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("selftest", "identity", "screen"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-commit", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.phase == "selftest":
        result = selftest()
        dump(args.out / "selftest.json", {**result, "run_commit": args.run_commit,
                                          "elapsed_seconds": time.monotonic() - started})
        print(json.dumps(result, sort_keys=True))
        return
    n3, current = verify_fixed_assets(args.out, args.run_commit)
    if args.phase == "screen":
        content_screen(args.out, n3, current)
    run_size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    require(run_size <= (1 << 30), "B7 run exceeded its 1 GiB allowance")
    free_bytes = shutil.disk_usage(ROOT).free
    require(free_bytes >= 40 * (1 << 30), "Cloud free space crossed stop line")
    dump(args.out / f"{args.phase}-receipt.json", {
        "phase": args.phase, "run_commit": args.run_commit, "preflight_sha256": PREFLIGHT_SHA,
        "elapsed_seconds": time.monotonic() - started,
        "run_size_bytes": run_size, "free_bytes": free_bytes,
    })


if __name__ == "__main__":
    main()
