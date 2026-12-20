"""Recompute B7 retrieval controls without detector scores or contact sheets."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
sys.path.insert(0, str(ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/research-code/snn_mast_baseline/optimization_b"))
import b7_audit

N3 = ROOT / "runs/r016_training_20261201/n3"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
SCREEN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/attempt-2"
RUN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1/replay-v2"


def main():
    n3 = torch.load(N3 / "features.pt", map_location="cpu", mmap=True, weights_only=True)
    current = torch.load(CURRENT, map_location="cpu", mmap=True, weights_only=True)
    n3_original = {
        row["sample_id"]: (index, row)
        for index, row in enumerate(n3["rows"])
        if row["split"] == "train" and row.get("condition") == "original"
    }
    n3_ids = list(n3_original)
    n3_rows = [n3_original[key][1] for key in n3_ids]
    current_indices = [index for index, row in enumerate(current["rows"])
                       if row["split"] in ("train", "calibration", "development_test")]
    current_rows = [current["rows"][index] for index in current_indices]
    n3_vectors = np.stack([n3["video"][index].numpy() for index, _ in n3_original.values()]).astype(np.float32)
    current_vectors = current["video"][current_indices].numpy().astype(np.float32)
    n3_vectors /= np.maximum(np.linalg.norm(n3_vectors, axis=1, keepdims=True), 1e-12)
    current_vectors /= np.maximum(np.linalg.norm(current_vectors, axis=1, keepdims=True), 1e-12)

    candidate_pairs = set()
    current_lookup = defaultdict(list)
    for index, row in enumerate(current_rows):
        for field in ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                      "original_sha256", "source_sha256", "dataset_member"):
            if row.get(field):
                current_lookup[(field, str(row[field]))].append(index)
    for query, row in enumerate(n3_rows):
        for field in ("sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                      "original_sha256", "source_sha256", "dataset_member"):
            if row.get(field) is not None:
                candidate_pairs.update((query, target)
                                       for target in current_lookup.get((field, str(row[field])), ()))
    embedding_candidates = set()
    for start in range(0, len(n3_vectors), 128):
        scores = n3_vectors[start:start + 128] @ current_vectors.T
        local = np.argpartition(scores, -50, axis=1)[:, -50:]
        for offset, indices in enumerate(local):
            for target in indices:
                if scores[offset, target] >= .8:
                    embedding_candidates.add((start + offset, int(target)))
    candidate_pairs.update(embedding_candidates)

    signatures = {}
    failures = []
    with (SCREEN / "multitime-signatures.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("error"):
                failures.append(record)
            else:
                signatures[record["key"]] = (
                    np.asarray(record["pts"], dtype=np.float64),
                    np.asarray(record["hashes"], dtype=np.uint64),
                )

    missing_n3 = [sample_id for sample_id in n3_ids if f"N3/{sample_id}" not in signatures]
    missing_current = [row["sample_id"] for row in current_rows
                       if f"B4/{row['sample_id']}" not in signatures]
    available_current = [index for index, row in enumerate(current_rows)
                         if f"B4/{row['sample_id']}" in signatures]
    first_hashes = [
        signatures[f"B4/{current_rows[index]['sample_id']}"][1][:4]
        for index in available_current
    ]
    max_times = max(map(len, first_hashes))
    packed = np.zeros((len(first_hashes), max_times, 4), dtype=np.uint64)
    lengths = np.asarray([len(item) for item in first_hashes], dtype=np.int16)
    for index, item in enumerate(first_hashes):
        packed[index, :len(item)] = item
    first_window_hits = set()
    for query, sample_id in enumerate(n3_ids):
        left = signatures[f"N3/{sample_id}"][1][:4]
        best = np.zeros(len(available_current), dtype=np.uint8)
        for shift in (-1, 0, 1):
            left_start, right_start = max(shift, 0), max(-shift, 0)
            length = min(len(left) - left_start, max_times - right_start)
            if length < 3:
                continue
            valid = np.flatnonzero(lengths >= right_start + length)
            if len(valid) == 0:
                continue
            xor = left[left_start:left_start + length][None, :, :] ^ \
                packed[valid, right_start:right_start + length, :]
            distances = b7_audit.BYTE_POPCOUNT[xor.view(np.uint8).reshape(len(valid), length, 4, 8)].sum(axis=-1)
            hits = np.any(distances <= 8, axis=-1).sum(axis=-1).astype(np.uint8)
            best[valid] = np.maximum(best[valid], hits)
        first_window_hits.update((query, available_current[int(target)])
                                 for target in np.flatnonzero(best >= 3))
    candidate_pairs.update(first_window_hits)

    b1_review = json.loads((ROOT / "runs/snn_ab_20261213_v1/opt_b/b1_dev996_20261213_v2/content-candidates.json").read_text())
    b1_receipt = json.loads((ROOT / "runs/snn_ab_20261213_v1/opt_b/b1_dev996_20261213_v2/content-screen.json").read_text())
    confirmed = {item["number"] for item in b1_receipt["confirmed_pairs"]}
    current_by_id = {row["sample_id"]: row for row in current_rows}
    positives = []
    for entry in b1_review["candidates"]:
        if entry["number"] not in confirmed:
            continue
        left = signatures.get(f"B4/{entry['samples'][0]}")
        right = signatures.get(f"B4/{entry['samples'][1]}")
        matches, offset = (b7_audit.ordered_offset_matches(*left, *right)
                           if left is not None and right is not None else (None, None))
        positives.append({"candidate_number": entry["number"], "samples": entry["samples"],
                          "multitime_matches": matches, "offset_seconds": offset})
    first_window_controls = [
        {
            "candidate_number": entry["number"],
            "hash_hits": entry["hash_hits"],
            "xclip_cosine": entry["cosine"],
            "detected": entry["hash_hits"] >= 3 or entry["cosine"] >= .985,
        }
        for entry in b1_review["candidates"]
        if entry["number"] in confirmed
    ]

    negatives = []
    rng = np.random.default_rng(202612167)
    available_n3 = [index for index, sample_id in enumerate(n3_ids)
                    if f"N3/{sample_id}" in signatures]
    while len(negatives) < 200 and available_n3 and available_current:
        query = int(available_n3[int(rng.integers(len(available_n3)))])
        target = int(available_current[int(rng.integers(len(available_current)))])
        if (query, target) in candidate_pairs:
            continue
        left = signatures[f"N3/{n3_ids[query]}"]
        right = signatures[f"B4/{current_rows[target]['sample_id']}"]
        matches, offset = b7_audit.ordered_offset_matches(*left, *right)
        negatives.append({"n3_sample": n3_ids[query], "current_sample": current_rows[target]["sample_id"],
                          "multitime_matches": matches, "offset_seconds": offset})

    partial = json.loads((SCREEN / "screen-candidates.partial.json").read_text())
    output = {
        "status": "controls_recomputed",
        "n3_rows": len(n3_rows),
        "current_rows": len(current_rows),
        "decoded_unique_videos": len(signatures),
        "decode_failures": failures,
        "missing_n3_signatures": missing_n3,
        "missing_current_signatures": missing_current,
        "candidate_pairs": len(candidate_pairs),
        "embedding_candidates": len(embedding_candidates),
        "first_window_hits": len(first_window_hits),
        "known_positive_controls": positives,
        "positive_control_recall": (
            sum(item["multitime_matches"] is not None and item["multitime_matches"] >= 3
                for item in positives) / sum(item["multitime_matches"] is not None for item in positives)
            if any(item["multitime_matches"] is not None for item in positives) else None),
        "first_window_positive_controls": first_window_controls,
        "first_window_positive_recall": (
            sum(item["detected"] for item in first_window_controls) /
            len(first_window_controls) if first_window_controls else None),
        "negative_control_pairs": negatives,
        "negative_control_flagged": sum(item["multitime_matches"] >= 3 for item in negatives),
        "negative_control_flag_rate": (
            sum(item["multitime_matches"] >= 3 for item in negatives) / len(negatives)
            if negatives else None),
        "controls_complete": (
            len(positives) >= 5 and all(item["multitime_matches"] is not None for item in positives)
            and len(negatives) == 200 and not missing_n3 and not missing_current),
        "partial_unreviewed_candidates": len(partial["positive_candidates"]),
        "partial_unreviewed_by_split": {
            split: sum(item["current_split"] == split for item in partial["positive_candidates"])
            for split in ("train", "calibration", "development_test")
        },
        "detector_scores_computed": False,
    }
    (RUN / "screen-controls.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: output[key] for key in (
        "status", "decoded_unique_videos", "candidate_pairs", "first_window_hits",
        "positive_control_recall", "negative_control_flag_rate",
        "partial_unreviewed_candidates", "partial_unreviewed_by_split")}, sort_keys=True))


if __name__ == "__main__":
    main()
