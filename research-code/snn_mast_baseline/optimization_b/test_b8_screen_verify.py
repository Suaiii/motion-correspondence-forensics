import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_screen_verify import rebuild_candidate_union, verify_routes


class B8ScreenVerifierTests(unittest.TestCase):
    def test_synthetic_rows_follow_full_frozen_current_library(self):
        decoys = [{"sample_id": f"d{i}", "cache_index": i, "identity_fields": {}}
                  for i in (3, 104, 4596)]
        queries = [{"sample_id": "q", "identity_fields": {}}]
        synthetic = [
            {"target_id": "s0", "candidate_row": 4597,
             "vector": np.asarray([1.0, 0.0], dtype=np.float32),
             "signature": np.zeros((4, 4), dtype=np.uint64)},
            {"target_id": "s1", "candidate_row": 4598,
             "vector": np.asarray([1.0, 0.0], dtype=np.float32),
             "signature": np.zeros((4, 4), dtype=np.uint64)},
        ]
        routes, _ = rebuild_candidate_union(
            ["q"], ["d3", "d104", "d4596"], queries, decoys, [0, 1, 2],
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 1.0]] * 3, dtype=np.float32),
            [np.zeros((4, 4), dtype=np.uint64)],
            [np.ones((4, 4), dtype=np.uint64)] * 3,
            synthetic,
        )
        self.assertEqual(len(routes["embedding_top50"]), 5)

    def test_embedding_top50_keeps_targets_with_failed_hash_signatures(self):
        queries = ["q"]
        decoys = ["d0", "d1", "d2"]
        embeddings = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
        query_embedding = np.asarray([[1.0, 0.0]], dtype=np.float32)
        query_hashes = [np.zeros((4, 4), dtype=np.uint64)]
        decoy_hashes = [
            np.zeros((4, 4), dtype=np.uint64),
            None,
            np.ones((4, 4), dtype=np.uint64),
        ]
        routes, union = rebuild_candidate_union(
            queries,
            decoys,
            [{"sample_id": "q", "identity_fields": {}}],
            [{"sample_id": "d0", "cache_index": 0, "identity_fields": {}},
             {"sample_id": "d1", "cache_index": 1, "identity_fields": {}},
             {"sample_id": "d2", "cache_index": 2, "identity_fields": {}}],
            [0, 2],
            query_embedding,
            embeddings,
            query_hashes,
            decoy_hashes,
            [],
        )
        self.assertEqual(len(routes["embedding_top50"]), 3)
        self.assertIn(("q", "d1"), routes["embedding_top50"])
        self.assertNotIn(("q", "d1"), routes["first_window_hash"])
        self.assertEqual(union, set().union(*routes.values()))

    def test_synthetic_controls_use_opaque_ids_and_independent_route_sets(self):
        query_hash = np.zeros((4, 4), dtype=np.uint64)
        synthetic = [{
            "target_id": "opaque-123",
            "candidate_row": 1,
            "vector": np.asarray([1.0, 0.0], dtype=np.float32),
            "signature": np.zeros((4, 4), dtype=np.uint64),
        }]
        routes, union = rebuild_candidate_union(
            ["q"],
            ["d"],
            [{"sample_id": "q", "identity_fields": {}}],
            [{"sample_id": "d", "cache_index": 0, "identity_fields": {}}],
            [0],
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 1.0]], dtype=np.float32),
            [query_hash],
            [np.ones((4, 4), dtype=np.uint64)],
            synthetic,
        )
        self.assertIn(("q", "opaque-123"), routes["first_window_embedding"])
        self.assertIn(("q", "opaque-123"), routes["first_window_hash"])
        self.assertEqual(verify_routes(routes, {key: set(value) for key, value in routes.items()}), True)
        self.assertIn(("q", "opaque-123"), union)

    def test_direct_identity_routes_are_rebuilt_from_blind_metadata(self):
        routes, _ = rebuild_candidate_union(
            ["youtube:abcdefghijk"],
            ["youtube:abcdefghijk"],
            [{"sample_id": "youtube:abcdefghijk",
              "identity_fields": {"sample_id": "youtube:abcdefghijk",
                                  "expected_sha256": "same-media"}}],
            [{"sample_id": "youtube:abcdefghijk",
              "cache_index": 0,
              "identity_fields": {"sample_id": "youtube:abcdefghijk",
                                  "expected_sha256": "same-media"}}],
            [0],
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray([[0.0, 1.0]], dtype=np.float32),
            [np.zeros((4, 4), dtype=np.uint64)],
            [np.ones((4, 4), dtype=np.uint64)],
            [],
        )
        self.assertIn(("youtube:abcdefghijk", "youtube:abcdefghijk"), routes["direct_lineage"])
        self.assertIn(("youtube:abcdefghijk", "youtube:abcdefghijk"), routes["direct_media_sha"])


if __name__ == "__main__":
    unittest.main()
