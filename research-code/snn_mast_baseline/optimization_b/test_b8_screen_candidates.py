import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_screen_candidates import generate


class B8CandidateGenerationTests(unittest.TestCase):
    def test_top50_uses_full_library_fixed_row_order_without_hash_signatures(self):
        decoys = [
            {
                "sample_id": f"decoy-{index:02d}",
                "cache_index": row,
                "identity_fields": {},
                "video_vector": [1.0, 0.0],
                "first_window_hashes": None,
            }
            for index, row in enumerate(range(50, -1, -1))
        ]
        payload = {
            "queries": [{
                "sample_id": "query",
                "identity_fields": {},
                "video_vector": [1.0, 0.0],
                "identity_fields": {},
                "first_window_hashes": [[0, 0, 0, 0]] * 4,
            }],
            "decoys": decoys,
            "synthetic_targets": [],
            "direct_lineage_pairs": [],
            "direct_media_sha_pairs": [],
        }
        result = generate(payload)
        self.assertEqual(result["expected_top50_pairs"], 50)
        self.assertEqual(result["route_pair_counts"]["embedding_top50"], 50)
        selected = {right for left, right in result["routes"]["embedding_top50"]}
        self.assertEqual(selected, {f"decoy-{index:02d}" for index in range(1, 51)})

    def test_opaque_synthetic_targets_compete_inside_pilot_top50(self):
        zero_hash = [[0, 0, 0, 0]] * 4
        payload = {
            "queries": [{
                "sample_id": "query",
                "identity_fields": {},
                "video_vector": [1.0, 0.0],
                "first_window_hashes": zero_hash,
            }],
            "decoys": [{
                "sample_id": f"decoy-{index:02d}",
                "cache_index": index,
                "identity_fields": {},
                "video_vector": [0.0, 1.0],
                "first_window_hashes": zero_hash,
            } for index in range(50)],
            "synthetic_targets": [{
                "target_id": "opaque-target",
                "candidate_row": 4597,
                "video_vector": [1.0, 0.0],
                "first_window_hashes": zero_hash,
            }],
            "direct_lineage_pairs": [],
            "direct_media_sha_pairs": [],
        }
        result = generate(payload)
        top50 = {right for left, right in result["routes"]["embedding_top50"]}
        self.assertIn("opaque-target", top50)
        self.assertEqual(result["expected_top50_pairs"], 50)


if __name__ == "__main__":
    unittest.main()
