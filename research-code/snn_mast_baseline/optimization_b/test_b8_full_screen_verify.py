import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from b8_full_screen_verify import (
    _unit_rows,
    rebuild_full_routes,
    select_negative_pairs,
)
from b8_screen_core import normalize_embeddings


class B8FullScreenVerifierTests(unittest.TestCase):
    def test_independent_vector_normalization_preserves_float32_cosine_order(self):
        rng = np.random.default_rng(918)
        query = rng.normal(size=(37, 32)).astype(np.float32)
        library = rng.normal(size=(83, 32)).astype(np.float32)
        np.testing.assert_array_equal(_unit_rows(query), normalize_embeddings(query))
        np.testing.assert_array_equal(_unit_rows(library), normalize_embeddings(library))
        for query_row in range(len(query)):
            production_scores = normalize_embeddings(library) @ normalize_embeddings(
                query[query_row:query_row + 1]
            )[0]
            verifier_scores = _unit_rows(library) @ _unit_rows(
                query[query_row:query_row + 1]
            )[0]
            np.testing.assert_array_equal(
                np.lexsort((np.arange(len(library)), -production_scores)),
                np.lexsort((np.arange(len(library)), -verifier_scores)),
            )

    def test_independent_route_rebuild_derives_lineage_from_identity_fields(self):
        hashes = np.zeros((4, 4), dtype="<u8").tolist()
        queries = [{
            "sample_id": "query-a",
            "cache_index": 17,
            "identity_fields": {
                "sample_id": "query-a",
                "ancestor_id": "ancestor-a",
                "expected_sha256": "media-sha-a",
            },
            "first_window_hashes": hashes,
        }]
        targets = [
            {
                "sample_id": "target-a",
                "cache_index": 0,
                "identity_fields": {
                    "sample_id": "target-a",
                    "ancestor_id": "ancestor-a",
                    "expected_sha256": "media-sha-a",
                },
                "first_window_hashes": hashes,
            },
            {
                "sample_id": "target-b",
                "cache_index": 1,
                "identity_fields": {"sample_id": "target-b"},
                "first_window_hashes": np.full((4, 4), 2**64 - 1, dtype=np.uint64).tolist(),
            },
        ]
        routes = rebuild_full_routes(
            queries,
            targets,
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            top_k=50,
        )
        self.assertEqual(routes["direct_lineage"], {0})
        self.assertEqual(routes["direct_media_sha"], {0})
        self.assertEqual(routes["embedding_top50"], {0, 1})
        self.assertEqual(routes["first_window_embedding"], {0})
        self.assertEqual(routes["first_window_hash"], {0})

    def test_negative_samples_follow_hash_order_and_exclusions(self):
        query_ids = ["q0", "q1"]
        target_ids = ["t0", "t1", "t2"]
        candidates = {(0, 0), (0, 1), (1, 2)}
        excluded = {(0, 0), (1, 1)}

        observed = select_negative_pairs(
            query_ids,
            target_ids,
            candidates,
            excluded,
            count=2,
            inside_candidates=True,
        )
        eligible = [
            pair for pair in candidates
            if pair not in excluded
        ]
        expected = sorted(
            eligible,
            key=lambda pair: hashlib.sha256(
                f"B8-negative-v1|{query_ids[pair[0]]}|{target_ids[pair[1]]}".encode()
            ).digest(),
        )[:2]
        self.assertEqual(observed, expected)

        external = select_negative_pairs(
            query_ids,
            target_ids,
            candidates,
            excluded,
            count=10,
            inside_candidates=False,
        )
        self.assertFalse(set(external) & candidates)
        self.assertFalse(set(external) & excluded)
        self.assertEqual(len(external), 2)

    def test_negative_sampling_membership_survives_blinded_manifest_shuffle(self):
        query_ids = ["q0", "q1"]
        target_ids = ["t0", "t1", "t2", "t3"]
        candidates = {(0, 0), (0, 1), (1, 0), (1, 2)}
        excluded = {(0, 0), (1, 1)}
        hard = select_negative_pairs(
            query_ids, target_ids, candidates, excluded, count=2,
            prefix="B8-hard-negative-v1", inside_candidates=True,
        )
        external = select_negative_pairs(
            query_ids, target_ids, candidates, excluded, count=2,
            prefix="B8-negative-v1", inside_candidates=False,
        )
        mixed = [
            ("candidate_union_hard_negative", query_ids[i], target_ids[j])
            for i, j in hard
        ] + [
            ("candidate_union_external_negative", query_ids[i], target_ids[j])
            for i, j in external
        ]
        mixed.reverse()
        hard_after_shuffle = {
            (left, right) for kind, left, right in mixed
            if kind == "candidate_union_hard_negative"
        }
        external_after_shuffle = {
            (left, right) for kind, left, right in mixed
            if kind == "candidate_union_external_negative"
        }
        self.assertEqual(
            hard_after_shuffle,
            {(query_ids[i], target_ids[j]) for i, j in hard},
        )
        self.assertEqual(
            external_after_shuffle,
            {(query_ids[i], target_ids[j]) for i, j in external},
        )


if __name__ == "__main__":
    unittest.main()
