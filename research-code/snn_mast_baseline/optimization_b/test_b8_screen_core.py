import unittest
from pathlib import Path
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_screen_core import (
    first_window_hits,
    first_window_hit_mask,
    hamming64,
    n3_production_batch_starts,
    pack_little_bit_order,
    stable_topk,
    strict_increasing_triple,
)


class B8ScreenCoreTests(unittest.TestCase):
    def test_n3_batches_follow_original_four_row_cache_boundaries(self):
        self.assertEqual(
            n3_production_batch_starts([1081, 7532, 6339, 17943, 16333, 10844]),
            [1080, 6336, 7532, 10844, 16332, 17940],
        )
        self.assertEqual(n3_production_batch_starts([]), [])
        with self.assertRaises(ValueError):
            n3_production_batch_starts([1], 0)

    def test_hash_bit_packing_and_hamming(self):
        bits = np.zeros(64, dtype=np.uint8)
        bits[0] = 1
        self.assertEqual(pack_little_bit_order(bits), 1 << 7)
        self.assertEqual(hamming64(0, (1 << 7) | (1 << 63)), 2)

    def test_first_window_accepts_only_four_positions_and_three_matches(self):
        left = np.zeros((4, 4), dtype="<u8")
        right = np.full((4, 4), np.iinfo(np.uint64).max, dtype="<u8")
        right[:3] = left[:3]
        result = first_window_hits(left, right)
        self.assertEqual(result["hit_count"], 3)
        self.assertTrue(result["detected"])
        with self.assertRaises(ValueError):
            first_window_hits(np.zeros((5, 4)), right)

    def test_first_window_checks_each_allowed_offset(self):
        rng = np.random.default_rng(8)
        right = rng.integers(0, 2**63, size=(4, 4), dtype=np.uint64)
        for shift in (-1, 1):
            left = rng.integers(0, 2**63, size=(4, 4), dtype=np.uint64)
            left_start, right_start = max(shift, 0), max(-shift, 0)
            length = 4 - abs(shift)
            left[left_start:left_start + length] = right[right_start:right_start + length]
            result = first_window_hits(left, right)
            self.assertTrue(result["detected"])
            self.assertEqual(result["shift"], shift)

    def test_vectorized_first_window_matches_scalar_exhaustive_results(self):
        rng = np.random.default_rng(4109)
        queries = rng.integers(0, 2**64, size=(12, 4, 4), dtype=np.uint64)
        targets = rng.integers(0, 2**64, size=(27, 4, 4), dtype=np.uint64)
        targets[0] = queries[2]
        targets[1, 1:] = queries[3, :3]
        targets[2, :3] = queries[4, 1:]
        targets[3] = 0
        for query in queries:
            expected = np.asarray([
                first_window_hits(query, target)["detected"] for target in targets
            ])
            np.testing.assert_array_equal(
                first_window_hit_mask(query, targets), expected
            )

    def test_multitime_requires_distinct_monotone_physical_pts(self):
        pts = np.asarray([0.0, 0.5, 1.0, 2.0])
        hashes = np.arange(8, dtype=np.uint64).reshape(4, 2)
        self.assertTrue(strict_increasing_triple(pts, pts + 0.25, hashes, hashes)["detected"])
        duplicate_pts = pts.copy()
        duplicate_pts[2] = duplicate_pts[1]
        with self.assertRaises(ValueError):
            strict_increasing_triple(duplicate_pts, pts, hashes, hashes)
        one_pts = np.asarray([1.0])
        one_hash = np.zeros((1, 2), dtype=np.uint64)
        self.assertFalse(strict_increasing_triple(one_pts, one_pts, one_hash, one_hash)["detected"])

    def test_multitime_enforces_both_clip_spans_and_offset_range(self):
        hashes = np.zeros((3, 2), dtype=np.uint64)
        left = np.asarray([0.0, 0.75, 1.5])
        right = np.asarray([0.0, 0.75, 1.0])
        self.assertTrue(strict_increasing_triple(left, right, hashes, hashes)["detected"])
        too_wide_left = np.asarray([0.0, 0.6, 1.2])
        too_wide_right = np.asarray([0.0, 0.1, 0.2])
        self.assertFalse(
            strict_increasing_triple(too_wide_left, too_wide_right, hashes, hashes)["detected"]
        )
        too_long = np.asarray([0.0, 0.8, 1.6])
        self.assertFalse(strict_increasing_triple(too_long, too_long, hashes, hashes)["detected"])

    def test_multitime_preserves_rational_offset_boundaries(self):
        left = ["0", "3/4", "3/2"]
        right = ["0", "1/4", "1"]
        hashes = np.zeros((3, 2), dtype=np.uint64)
        result = strict_increasing_triple(left, right, hashes, hashes)
        self.assertTrue(result["detected"])
        self.assertEqual(result["witness"]["offsets"], ["0", "1/2", "1/2"])
        self.assertEqual(Fraction(result["witness"]["offsets"][1]), Fraction(1, 2))

    def test_topk_breaks_ties_by_fixed_row(self):
        np.testing.assert_array_equal(stable_topk(np.asarray([0.8, 0.8, 0.5]), 2), [0, 1])

    def test_degenerate_hash_collisions_remain_observable(self):
        all_zero = np.zeros((4, 4), dtype="<u8")
        result = first_window_hits(all_zero, all_zero)
        self.assertTrue(result["detected"])
        self.assertEqual(result["hit_count"], 4)


if __name__ == "__main__":
    unittest.main()
