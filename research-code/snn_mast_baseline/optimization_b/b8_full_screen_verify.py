"""Independent exhaustive verifier for the B8 full-library candidate routes."""

from collections import defaultdict
import hashlib
import heapq
import re
from pathlib import Path

import numpy as np

BYTE_COUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _unit_rows(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("invalid full-screen embedding matrix")
    norms = np.sqrt(np.sum(values * values, axis=1, dtype=np.float64))
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm full-screen embedding")
    return values / norms[:, None]


def _direct_pairs(queries, current):
    by_token = defaultdict(set)
    by_sha = defaultdict(set)
    for current_index, row in enumerate(current):
        for token in _normalized_tokens(row["identity_fields"]):
            by_token[token].add(current_index)
        for field in ("expected_sha256", "original_sha256", "source_sha256"):
            if row["identity_fields"].get(field):
                by_sha[(field, row["identity_fields"][field])].add(current_index)
    lineage_pairs = set()
    media_pairs = set()
    for query_index, row in enumerate(queries):
        candidates = set()
        for token in _normalized_tokens(row["identity_fields"]):
            candidates.update(by_token.get(token, ()))
        lineage_pairs.update(query_index * len(current) + index for index in candidates)
        exact = set()
        for field in ("expected_sha256", "original_sha256", "source_sha256"):
            value = row["identity_fields"].get(field)
            if value:
                exact.update(by_sha.get((field, value), ()))
        media_pairs.update(query_index * len(current) + index for index in exact)
    return lineage_pairs, media_pairs


def _normalized_tokens(fields):
    tokens = set()
    for key in (
        "sample_id", "ancestor_id", "source_video_id", "video_id",
        "dataset_member", "official_member", "path",
    ):
        value = fields.get(key)
        if not value:
            continue
        text = Path(str(value)).name if key == "path" else str(value)
        tokens.add(text)
        tokens.add(text.rsplit(".", 1)[0])
        tokens.update(re.findall(
            r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])", text
        ))
    return {
        token.removeprefix("youtube:")
        for token in tokens
        if token
    }


def _hash_flags(query_hashes, current_hashes):
    if query_hashes is None or current_hashes is None:
        return np.zeros(len(current_hashes) if current_hashes is not None else 0,
                        dtype=bool)
    query = np.asarray(query_hashes, dtype="<u8")
    current = np.asarray(current_hashes, dtype="<u8")
    if query.shape != (4, 4) or current.ndim != 3 or current.shape[1:] != (4, 4):
        raise ValueError("invalid first-window signature matrix")
    max_hits = np.zeros(len(current), dtype=np.uint8)
    for shift in (-1, 0, 1):
        left_start, right_start = (max(shift, 0), max(-shift, 0))
        frame_count = 4 - abs(shift)
        xor_values = (
            query[left_start:left_start + frame_count][None, :, :]
            ^ current[:, right_start:right_start + frame_count, :]
        )
        distances = BYTE_COUNT[
            xor_values.view(np.uint8).reshape(len(current), frame_count, 4, 8)
        ].sum(axis=3)
        frame_hits = (distances <= 8).any(axis=2).sum(axis=1).astype(np.uint8)
        max_hits = np.maximum(max_hits, frame_hits)
    return max_hits >= 3


def rebuild_full_routes(queries, current, query_vectors, current_vectors, top_k=50):
    query_vectors = _unit_rows(query_vectors)
    current_vectors = _unit_rows(current_vectors)
    if len(queries) != len(query_vectors) or len(current) != len(current_vectors):
        raise ValueError("full-screen row/vector count mismatch")
    if any(row.get("cache_index") != index for index, row in enumerate(current)):
        raise ValueError("current records are not in frozen cache-row order")

    lineage_pairs, media_pairs = _direct_pairs(queries, current)
    routes = {
        "direct_lineage": lineage_pairs,
        "direct_media_sha": media_pairs,
        "embedding_top50": set(),
        "first_window_embedding": set(),
        "first_window_hash": set(),
    }
    current_hashes = [
        np.asarray(row["first_window_hashes"], dtype="<u8")
        if row["first_window_hashes"] is not None else None
        for row in current
    ]
    valid_hash_rows = [index for index, value in enumerate(current_hashes) if value is not None]
    packed_valid = (
        np.stack([current_hashes[index] for index in valid_hash_rows])
        if valid_hash_rows else np.empty((0, 4, 4), dtype="<u8")
    )
    row_ids = np.arange(len(current), dtype=np.int64)
    all_rows = np.arange(len(current), dtype=np.int64)
    for query_index, query in enumerate(queries):
        similarities = current_vectors @ query_vectors[query_index]
        order = np.lexsort((row_ids, -similarities))[:min(top_k, len(current))]
        routes["embedding_top50"].update(
            query_index * len(current) + int(index) for index in order
        )
        routes["first_window_embedding"].update(
            query_index * len(current) + int(index)
            for index in all_rows if similarities[index] >= .985
        )
        if query["first_window_hashes"] is not None and len(packed_valid):
            flags = _hash_flags(query["first_window_hashes"], packed_valid)
            routes["first_window_hash"].update(
                query_index * len(current) + valid_hash_rows[position]
                for position in np.flatnonzero(flags)
            )
    return routes


def route_digest(values):
    array = np.asarray(sorted(values), dtype="<u8")
    return __import__("hashlib").sha256(array.tobytes()).hexdigest()


def select_negative_pairs(
    query_ids,
    target_ids,
    candidate_pairs,
    excluded_pairs,
    *,
    count=200,
    prefix="B8-negative-v1",
    inside_candidates,
):
    if count < 0:
        raise ValueError("negative sample count must be nonnegative")
    query_ids = list(query_ids)
    target_ids = list(target_ids)
    candidate_pairs = set(candidate_pairs)
    excluded_pairs = set(excluded_pairs)
    pool = candidate_pairs if inside_candidates else None
    selected = []
    for query_index, query_id in enumerate(query_ids):
        for target_index, target_id in enumerate(target_ids):
            pair = (query_index, target_index)
            if pool is not None and pair not in pool:
                continue
            if pool is None and pair in candidate_pairs:
                continue
            if pair in excluded_pairs:
                continue
            digest = hashlib.sha256(
                f"{prefix}|{query_id}|{target_id}".encode()
            ).digest()
            if count == 0:
                continue
            score = int.from_bytes(digest, "big")
            item = (-score, -query_index, -target_index, query_index, target_index)
            if len(selected) < count:
                heapq.heappush(selected, item)
            elif item[:3] > selected[0][:3]:
                heapq.heapreplace(selected, item)
    selected.sort(key=lambda item: (-item[0], -item[1], -item[2]))
    return [(query_index, target_index)
            for _, _, _, query_index, target_index in selected]
