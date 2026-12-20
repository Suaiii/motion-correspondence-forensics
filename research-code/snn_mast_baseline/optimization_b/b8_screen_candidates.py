"""Generate score-blind B8 candidate routes from a truth-free input file."""

import json
from pathlib import Path
import re
import sys

import numpy as np

from b8_screen_core import first_window_hits, full_library_topk, normalize_embeddings


def _lineage_values(row):
    values = set()
    for field in (
        "sample_id", "ancestor_id", "source_video_id", "video_id",
        "dataset_member", "official_member",
    ):
        value = row.get(field)
        if not value:
            continue
        text = str(value)
        values.add(text)
        values.add(text.rsplit(".", 1)[0])
        values.update(re.findall(
            r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])", text
        ))
    path = row.get("path")
    if path:
        name = Path(path).name
        values.add(name)
        values.add(name.rsplit(".", 1)[0])
        values.update(re.findall(
            r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{11}(?![A-Za-z0-9_-])", name
        ))
    return {value.removeprefix("youtube:") for value in values if value}


def _direct_routes(queries, decoys):
    lineage = set()
    media_sha = set()
    for query in queries:
        q_lineage = _lineage_values(query["identity_fields"])
        q_fields = query["identity_fields"]
        for decoy in decoys:
            d_lineage = _lineage_values(decoy["identity_fields"])
            d_fields = decoy["identity_fields"]
            pair = (query["sample_id"], decoy["sample_id"])
            if q_lineage & d_lineage:
                lineage.add(pair)
            if any(
                q_fields.get(field) and q_fields.get(field) == d_fields.get(field)
                for field in ("expected_sha256", "original_sha256", "source_sha256")
            ):
                media_sha.add(pair)
    return lineage, media_sha


def generate(payload):
    queries = payload["queries"]
    decoys = payload["decoys"]
    synthetic = payload["synthetic_targets"]
    query_vectors = normalize_embeddings(
        np.asarray([row["video_vector"] for row in queries], dtype=np.float32)
    )
    decoy_vectors = normalize_embeddings(
        np.asarray([row["video_vector"] for row in decoys], dtype=np.float32)
    )
    synthetic_vectors = normalize_embeddings(
        np.asarray([row["video_vector"] for row in synthetic], dtype=np.float32)
    ) if synthetic else np.empty((0, decoy_vectors.shape[1]), dtype=np.float32)
    target_vectors = np.concatenate((decoy_vectors, synthetic_vectors), axis=0)
    target_ids = [row["sample_id"] for row in decoys] + [
        row["target_id"] for row in synthetic
    ]
    target_row_ids = np.asarray(
        [row["cache_index"] for row in decoys] +
        [row["candidate_row"] for row in synthetic],
        dtype=np.int64,
    )
    routes = {
        "direct_lineage": set(),
        "direct_media_sha": set(),
        "embedding_top50": set(),
        "first_window_embedding": set(),
        "first_window_hash": set(),
    }
    routes["direct_lineage"], routes["direct_media_sha"] = _direct_routes(queries, decoys)
    for query_index, query in enumerate(queries):
        for row_id, _ in full_library_topk(query_vectors[query_index], target_vectors,
                                           target_row_ids, 50):
            target_index = int(np.flatnonzero(target_row_ids == row_id)[0])
            routes["embedding_top50"].add((query["sample_id"], target_ids[target_index]))
        similarities = target_vectors @ query_vectors[query_index]
        for target_index, similarity in enumerate(similarities):
            target_id = target_ids[target_index]
            pair = (query["sample_id"], target_id)
            if float(similarity) >= .985:
                routes["first_window_embedding"].add(pair)
            signature = (
                decoys[target_index]["first_window_hashes"]
                if target_index < len(decoys)
                else synthetic[target_index - len(decoys)]["first_window_hashes"]
            )
            if signature is not None and query["first_window_hashes"] is not None and first_window_hits(
                np.asarray(query["first_window_hashes"], dtype="<u8"),
                np.asarray(signature, dtype="<u8"),
            )["detected"]:
                routes["first_window_hash"].add(pair)
    union = set().union(*routes.values())
    return {
        "routes": {name: sorted(pairs) for name, pairs in routes.items()},
        "candidate_union": sorted(union),
        "route_pair_counts": {name: len(pairs) for name, pairs in routes.items()},
        "unique_candidate_pairs": len(union),
        "expected_top50_pairs": len(queries) * min(50, len(target_ids)),
    }


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: b8_screen_candidates.py INPUT.json OUTPUT.json")
    input_path, output_path = map(Path, argv[1:])
    payload = json.loads(input_path.read_text())
    result = generate(payload)
    output_path.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv)
