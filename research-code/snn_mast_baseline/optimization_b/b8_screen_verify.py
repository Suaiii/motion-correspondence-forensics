"""Independent score-blind candidate-union verifier for B8 pilot records."""

import numpy as np
from pathlib import Path
import re

from b8_screen_core import first_window_hits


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
    return {token.removeprefix("youtube:") for token in tokens if token}


def _identity_routes(queries, decoys):
    lineage_pairs = set()
    sha_pairs = set()
    for query in queries:
        q_fields = query["identity_fields"]
        q_tokens = _normalized_tokens(q_fields)
        for decoy in decoys:
            d_fields = decoy["identity_fields"]
            pair = (query["sample_id"], decoy["sample_id"])
            if q_tokens.intersection(_normalized_tokens(d_fields)):
                lineage_pairs.add(pair)
            if any(
                q_fields.get(field)
                and q_fields.get(field) == d_fields.get(field)
                for field in ("expected_sha256", "original_sha256", "source_sha256")
            ):
                sha_pairs.add(pair)
    return lineage_pairs, sha_pairs


def _finite_matrix(values, name):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError(f"{name} contains zero-norm rows")
    return matrix / norms


def _sorted_top50(query, target_matrix, row_ids, limit=50):
    scores = target_matrix @ query
    ranked = list(zip(row_ids, scores.tolist(), range(len(row_ids))))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:min(limit, len(ranked))]


def rebuild_candidate_union(
    query_ids,
    decoy_ids,
    query_records,
    decoy_records,
    valid_decoy_indices,
    query_vectors,
    target_vectors,
    query_hashes,
    decoy_hashes,
    synthetic_targets,
    cosine_threshold=0.985,
):
    query_ids = list(query_ids)
    decoy_ids = list(decoy_ids)
    valid_decoy_indices = list(valid_decoy_indices)
    query_vectors = _finite_matrix(query_vectors, "query_vectors")
    target_vectors = _finite_matrix(target_vectors, "target_vectors")
    if len(query_ids) != len(query_vectors) or len(decoy_ids) != len(target_vectors):
        raise ValueError("embedding rows do not match query or target IDs")
    if len(decoy_records) != len(decoy_ids) or len(decoy_hashes) != len(decoy_ids):
        raise ValueError("decoy records and hashes do not match IDs")
    if len(query_hashes) != len(query_ids):
        raise ValueError("query hashes do not match IDs")

    rebuilt_lineage, rebuilt_sha = _identity_routes(query_records, decoy_records)
    routes = {
        "direct_lineage": rebuilt_lineage,
        "direct_media_sha": rebuilt_sha,
        "first_window_hash": set(),
        "first_window_embedding": set(),
        "embedding_top50": set(),
    }
    combined_vectors = np.concatenate((
        target_vectors,
        _finite_matrix(
            np.asarray([target["vector"] for target in synthetic_targets], dtype=np.float32),
            "synthetic target vectors",
        ),
    ), axis=0) if synthetic_targets else target_vectors
    combined_row_ids = (
        [int(row["cache_index"]) for row in decoy_records] +
        [int(target["candidate_row"]) for target in synthetic_targets]
    )
    combined_ids = decoy_ids + [target["target_id"] for target in synthetic_targets]
    if len(set(combined_row_ids)) != len(combined_row_ids):
        raise ValueError("combined candidate target row IDs are not unique")
    for position, target in enumerate(synthetic_targets, len(decoy_records)):
        if combined_row_ids[position] < combined_row_ids[position - 1]:
            raise ValueError("synthetic candidate row IDs do not follow the frozen target order")
    for query_index, query_id in enumerate(query_ids):
        for row_id, similarity, target_position in _sorted_top50(
            query_vectors[query_index], combined_vectors, combined_row_ids
        ):
            routes["embedding_top50"].add(
                (query_id, combined_ids[target_position])
            )
        for row_index, target_id in enumerate(combined_ids):
            if float(combined_vectors[row_index] @ query_vectors[query_index]) >= cosine_threshold:
                routes["first_window_embedding"].add((query_id, target_id))
        for row_index in valid_decoy_indices:
            decoy_id = decoy_ids[row_index]
            if query_hashes[query_index] is not None and first_window_hits(
                query_hashes[query_index], decoy_hashes[row_index]
            )["detected"]:
                routes["first_window_hash"].add((query_id, decoy_id))
        for target in synthetic_targets:
            if query_hashes[query_index] is not None and first_window_hits(
                query_hashes[query_index], target["signature"]
            )["detected"]:
                routes["first_window_hash"].add((query_id, target["target_id"]))
    return routes, set().union(*routes.values())


def verify_routes(main_routes, independent_routes):
    normalized_main = {key: set(value) for key, value in main_routes.items()}
    normalized_independent = {key: set(value) for key, value in independent_routes.items()}
    if normalized_main != normalized_independent:
        raise AssertionError("candidate route sets differ")
    return True
