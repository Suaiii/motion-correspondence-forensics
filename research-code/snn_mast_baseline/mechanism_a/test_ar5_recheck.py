"""Synthetic tests for the CPU-only closeout and threshold edge cases."""

import io
import unittest

import numpy as np

from ar5_recheck import Comparisons, cell_metrics, concordance, descending_rank, gate
from ar5_tables import emit


class AuditTests(unittest.TestCase):
    def test_weighted_ties_and_zero_mass(self):
        real = np.array([3, 1, 0, 1, 2, 2])
        fake = np.array([2, 3, 1, 4, 0, 2])
        w = np.array([[1]*6, [0, 2, 1, 1, 0, 2], [6, 0, 0, 0, 0, 0]])
        result = concordance(real, fake, w)
        for i, weights in enumerate(w):
            left, right = np.repeat(real, weights), np.repeat(fake, weights)
            credit = np.mean([float(f > r) + .5 * (r == f) for f in right for r in left])
            self.assertAlmostEqual(result[i], credit)
            for rank in range(1, 7):
                self.assertEqual(descending_rank(real, w, rank)[i], sorted(left)[-rank])

    def test_strict_cutoff_and_partial_tied_group(self):
        # Constant scores produce no strict detections. Interpolation accepts
        # 5% of the whole tie group, and all positive-negative pairs are ties.
        cal = np.ones(400)
        scores = [np.ones(29)] * 3
        target = {}
        for alpha in ("0.05", "0.01"):
            target[alpha] = dict(cutoff=1, calibration_fp=0)
            for scheme in ("fixed", "recalibrated"):
                for role in ("seen", "held", "fpr"):
                    target[f"{alpha}|{scheme}|{role}"] = 0.
        target.update({"equal5|seen": .05, "equal5|held": .05, "auroc|seen": .5,
                       "auroc|held": .5, "auroc|macro": .5})
        stats, labels = cell_metrics(cal, scores, np.ones((2, 29), int), np.ones((2, 400), int),
                                     target, Comparisons())
        self.assertFalse(any(x.any() for x in labels.values()))
        np.testing.assert_allclose(stats["equal5|held"], .05)

    def test_screen_integer_boundaries(self):
        nets = {(989, "held"): np.array([[0, 0], [30, 30], [30, 29]]),
                (993, "held"): np.ones((3, 2), int),
                (989, "fpr"): np.array([[14, 0], [0, 0], [0, 0]]),
                (989, "seen"): np.array([[-118, 0], [0, 0], [0, 0]])}
        self.assertTrue(all(gate(nets, .001).values()))
        nets[989, "held"][1, 1] -= 1
        nets[989, "fpr"][0, 0] += 1
        nets[989, "seen"][0, 0] -= 1
        failed = {k for k, v in gate(nets, 0).items() if not v}
        self.assertEqual(failed, {"held_macro", "fpr_directions", "seen_macro", "equal_fpr"})
        nets[989, "held"] = np.array([[0, 0], [0, 0], [-1, 200]])
        nets[993, "held"][:] = 0
        flags = gate(nets, .001)
        self.assertFalse(flags["held_directions"] or flags["positive_seeds"] or flags["panel993"])

    def test_reject_corrupt_exports_and_wrong_counts(self):
        with self.assertRaisesRegex(ValueError, "sealed"):
            emit(b"{}", "endpoints", io.StringIO())
        with self.assertRaisesRegex(ValueError, "integer mismatch"):
            Comparisons().match([2, 1], [1, 2], "row", True)


if __name__ == "__main__":
    unittest.main()
