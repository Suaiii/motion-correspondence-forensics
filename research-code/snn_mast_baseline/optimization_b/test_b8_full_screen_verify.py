import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_full_screen_verify import select_negative_pairs


class B8FullScreenVerifierTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
