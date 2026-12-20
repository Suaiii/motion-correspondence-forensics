"""Independent post-run verification for B8 full-screen-03 artifacts."""

from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
RUN_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/full-screen-03"
RUN = RUN_ROOT / "results"
N3 = ROOT / "runs/r016_training_20261201/n3"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_full_screen_verify import (
    rebuild_full_routes,
    route_digest,
    select_negative_pairs,
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify():
    receipt_path = RUN / "full-screen-receipt.json"
    receipt = json.loads(receipt_path.read_text())
    queries = _jsonl(RUN / "n3-signatures.jsonl")
    targets = _jsonl(RUN / "current-signatures.jsonl")
    n3 = torch.load(N3 / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    current = torch.load(CURRENT, map_location="cpu", weights_only=True, mmap=True)

    if len(queries) != 19560 or len(targets) != 4597:
        raise AssertionError("frozen signature denominators mismatch")
    if any(row.get("cache_index") != index for index, row in enumerate(targets)):
        raise AssertionError("target cache row ordering changed")
    query_vectors = np.stack([
        n3["video"][row["cache_index"]].numpy() for row in queries
    ])
    target_vectors = current["video"].numpy()
    routes = rebuild_full_routes(
        queries, targets, query_vectors, target_vectors, top_k=50
    )
    if len(routes["embedding_top50"]) != 978000:
        raise AssertionError("independent top-50 denominator mismatch")
    expected_names = set(receipt["candidate_routes"])
    if set(routes) != expected_names:
        raise AssertionError("route-name mismatch")
    route_results = {}
    for name, values in routes.items():
        expected = receipt["candidate_routes"][name]
        actual_digest = route_digest(values)
        if len(values) != expected["pairs"] or actual_digest != expected["sha256"]:
            raise AssertionError(
                f"independent route mismatch: {name} "
                f"{len(values)}/{actual_digest} != "
                f"{expected['pairs']}/{expected['sha256']}"
            )
        route_results[name] = {"pairs": len(values), "sha256": actual_digest}
    union = set().union(*routes.values())
    if len(union) != receipt["candidate_union_pairs"]:
        raise AssertionError("independent union denominator mismatch")

    report_pairs = _jsonl(RUN / "candidate-pairs.jsonl")
    if len(report_pairs) != len(union):
        raise AssertionError("candidate-pair report row count mismatch")
    target_splits = [row["split"] for row in targets]
    split_counts = Counter()
    observed_pair_ids = set()
    legacy_candidate_counts = Counter()
    for row in report_pairs:
        query_index, target_index = row["n3_index"], row["current_index"]
        pair_id = query_index * len(targets) + target_index
        if pair_id in observed_pair_ids:
            raise AssertionError("duplicate pair in candidate-pair report")
        observed_pair_ids.add(pair_id)
        if pair_id not in union:
            raise AssertionError("candidate-pair report contains non-candidate pair")
        route_names = sorted(name for name, pairs in routes.items() if pair_id in pairs)
        if not route_names or set(row["routes"]) != set(route_names):
            raise AssertionError("candidate-pair route annotation mismatch")
        if row["split"] != target_splits[target_index]:
            raise AssertionError("candidate-pair split mismatch")
        split_counts[(row["split"], "all")] += 1
        for name in route_names:
            split_counts[(row["split"], name)] += 1
        if row["strict_multitime_detected"]:
            split_counts[(row["split"], "strict_multitime")] += 1
        legacy_candidate_counts[
            (row["split"], "legacy_21050_carried" if row["legacy_candidate"]
             else "new_candidate_pairs")
        ] += 1
    if observed_pair_ids != union:
        raise AssertionError("candidate-pair report does not cover the exact union")
    normalized_split_counts = {
        f"{split}/{route}": count
        for (split, route), count in split_counts.items()
    }
    if normalized_split_counts != receipt["candidate_pairs_by_split_route"]:
        raise AssertionError("per-split candidate route counts mismatch")
    normalized_legacy_counts = {
        f"{split}/{kind}": count
        for (split, kind), count in legacy_candidate_counts.items()
    }
    if normalized_legacy_counts != receipt["legacy_21050_overlap_and_new_candidates"]:
        raise AssertionError("legacy/new candidate counts mismatch")

    review_rows = list(csv.DictReader(
        (RUN / receipt["blind_review_manifest"]).open()
    ))
    if len(review_rows) != receipt["blind_review_sheet_count"]:
        raise AssertionError("substantive blind review row count mismatch")
    negative_path = RUN / receipt["negative_control_samples"]["blind_review_manifest"]
    negative_rows = list(csv.DictReader(negative_path.open()))
    if len(negative_rows) != 400:
        raise AssertionError("full-screen negative review count mismatch")
    if any(row.get("visual_decision") or row.get("reason") for row in review_rows + negative_rows):
        raise AssertionError("blind review file contains prefilled decisions")
    if any(row.get("render_failure") for row in review_rows + negative_rows):
        raise AssertionError("blind review contact sheet render failed")
    if any("kind" in row for row in negative_rows):
        raise AssertionError("negative manifest exposes blind group")

    legacy_path = (
        ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
        / "attempt-2/screen-candidates.partial.json"
    )
    legacy_data = json.loads(legacy_path.read_text())
    legacy_candidate_pairs = {
        (row["n3_sample"], row["current_sample"])
        for row in legacy_data["positive_candidates"]
    }
    controls_path = (
        ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
        / "replay-v2/screen-controls.json"
    )
    controls = json.loads(controls_path.read_text())
    legacy_negative_pairs = {
        (row["n3_sample"], row["current_sample"])
        for row in controls["negative_control_pairs"]
    }
    legacy_negative_pairs.update(
        tuple(row["samples"]) for row in controls["known_positive_controls"]
    )
    query_index = {row["sample_id"]: i for i, row in enumerate(queries)}
    target_index = {row["sample_id"]: i for i, row in enumerate(targets)}
    legacy_indices = {
        (query_index[left], target_index[right])
        for left, right in legacy_candidate_pairs | legacy_negative_pairs
        if left in query_index and right in target_index
    }
    excluded_pair_ids = {
        i * len(targets) + j for i, j in legacy_indices
    }
    candidate_indices = {
        divmod(pair_id, len(targets)) for pair_id in union
    }
    query_ids = [row["sample_id"] for row in queries]
    target_ids = [row["sample_id"] for row in targets]
    expected_hard = select_negative_pairs(
        query_ids, target_ids, candidate_indices, legacy_indices,
        count=200, prefix="B8-hard-negative-v1", inside_candidates=True,
    )
    expected_external = select_negative_pairs(
        query_ids, target_ids, candidate_indices, legacy_indices,
        count=200, prefix="B8-negative-v1", inside_candidates=False,
    )
    answer_path = RUN / "truth-private/negative-answer-key.json"
    answer = json.loads(answer_path.read_text())["pairs"]
    answers_by_kind = {
        kind: [(row["query_id"], row["target_id"])
               for row in answer if row["kind"] == kind]
        for kind in (
            "candidate_union_hard_negative",
            "candidate_union_external_negative",
        )
    }
    expected_by_kind = {
        "candidate_union_hard_negative": [
            (query_ids[i], target_ids[j]) for i, j in expected_hard
        ],
        "candidate_union_external_negative": [
            (query_ids[i], target_ids[j]) for i, j in expected_external
        ],
    }
    for kind, expected_pairs in expected_by_kind.items():
        if len(answers_by_kind[kind]) != len(expected_pairs) \
                or set(answers_by_kind[kind]) != set(expected_pairs):
            raise AssertionError(f"negative pair sampling mismatch: {kind}")
    if len({(row["query_id"], row["target_id"]) for row in answer}) != 400:
        raise AssertionError("negative answer-key pairs are not unique")
    manifest_ids = {row["pair_id"] for row in negative_rows}
    answer_manifest_ids = {
        hashlib.sha256(
            f"B8-full-negative-v1|{row['query_id']}|{row['target_id']}".encode()
        ).hexdigest()
        for row in answer
    }
    if manifest_ids != answer_manifest_ids:
        raise AssertionError("blind negative manifest does not match answer key")

    return {
        "run_id": receipt["run_id"],
        "receipt_sha256": _sha(receipt_path),
        "signature_sha256": {
            "n3": _sha(RUN / "n3-signatures.jsonl"),
            "current": _sha(RUN / "current-signatures.jsonl"),
        },
        "candidate_pairs_sha256": _sha(RUN / "candidate-pairs.jsonl"),
        "route_rebuild_passed": True,
        "routes": route_results,
        "union_pairs": len(union),
        "union_sha256": route_digest(union),
        "candidate_rows_verified": len(report_pairs),
        "candidate_pairs_by_split_route": normalized_split_counts,
        "legacy_candidate_counts": normalized_legacy_counts,
        "new_substantive_review_rows": len(review_rows),
        "negative_review_rows": len(negative_rows),
        "negative_pair_sampling_verified": True,
        "negative_pair_counts": {
            kind: len(pairs) for kind, pairs in answers_by_kind.items()
        },
        "blind_decisions_prefilled": False,
        "contact_sheets_rendered": True,
    }


if __name__ == "__main__":
    result = verify()
    output = RUN / os.environ.get(
        "B8_VERIFY_OUTPUT", "independent-receipt-verification.json"
    )
    with output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))
