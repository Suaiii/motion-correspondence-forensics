"""Synthetic correctness tests for the preregistered A-R4 operators and fit."""

import unittest

import numpy as np

from ar4_fit import fit_beta
from ar4_gate import explicit_neighborhood, variants
from ar4_audit import VERSIONS, auc_rank
from ar4_admit import panel_positions_in_sorted_rows
from ar4_extract import partition_batches
from ar4_queue import EXPECTED_GATE_ROWS, pilot_cells_match


def point_tracks(xs, ys=None, background=0.125, amplitude=0.5):
    xs = np.asarray(xs, dtype=np.int64)
    if xs.ndim == 1:
        xs = xs[None, :]
    if ys is None:
        ys = np.full_like(xs, 6)
    else:
        ys = np.asarray(ys, dtype=np.int64)
        if ys.ndim == 1:
            ys = ys[None, :]
    out = np.full((len(xs), 8, 14, 14), background, dtype=np.float64)
    for clip in range(len(xs)):
        for frame in range(8):
            out[clip, frame, ys[clip, frame], xs[clip, frame]] += amplitude
    return out


class TestA4Operators(unittest.TestCase):
    def test_adjacent_stationary_reversed_and_jump(self):
        adjacent = point_tracks(np.arange(3, 11))
        stationary = point_tracks(np.full(8, 6))
        reversed_track = point_tracks(np.arange(10, 2, -1))
        jump = point_tracks(np.array([3, 7, 4, 8, 5, 9, 6, 10]))
        result = variants(np.concatenate((adjacent, stationary, reversed_track, jump)))
        np.testing.assert_allclose(result["N"], (1.0, 1.0, 1.0, 0.0), atol=1e-14, rtol=0)
        np.testing.assert_allclose(result["I"], (0.0, 1.0, 0.0, 0.0), atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            result["N"], explicit_neighborhood(np.concatenate((adjacent, stationary, reversed_track, jump))),
            atol=1e-14, rtol=0,
        )

    def test_spatial_shift_counterfactual(self):
        xs = np.mod(2 + 7 * np.arange(8), 14)
        gates = point_tracks(xs)
        got = variants(gates)
        self.assertAlmostEqual(got["N"][0], 0.0, places=14)
        self.assertAlmostEqual(got["S"][0], 1.0, places=14)
        self.assertAlmostEqual(
            got["S"][0], explicit_neighborhood(gates, previous_shift=7)[0], places=14
        )

    def test_time_reorder_changes_only_new_scalar(self):
        gates = point_tracks(np.arange(3, 11))
        result = variants(gates)
        order = np.asarray((0, 4, 1, 5, 2, 6, 3, 7))
        shuffled = variants(gates[:, order])
        self.assertAlmostEqual(result["N"][0], 1.0, places=14)
        self.assertAlmostEqual(shuffled["N"][0], 0.0, places=14)

    def test_uniform_flash_full_zero_and_edge(self):
        flash = np.broadcast_to(
            0.125 + np.arange(8, dtype=np.float64)[None, :, None, None] / 32,
            (1, 8, 14, 14),
        )
        np.testing.assert_array_equal(variants(flash)["N"], (0.0,))
        self.assertGreater(variants(flash)["U"][0], 0.0)
        zeros = np.zeros((2, 8, 14, 14), dtype=np.float64)
        for key, value in variants(zeros).items():
            np.testing.assert_array_equal(value, (0.0, 0.0), err_msg=key)
        edge = point_tracks(np.arange(8), ys=np.zeros(8, dtype=np.int64))
        self.assertAlmostEqual(variants(edge)["N"][0], 1.0, places=14)
        self.assertAlmostEqual(variants(edge)["N"][0], explicit_neighborhood(edge)[0], places=14)

    def test_explicit_sum_for_each_variant(self):
        rng = np.random.default_rng(44)
        gates = rng.uniform(0, 1, size=(3, 8, 14, 14))
        computed = variants(gates)
        self.assertTrue(np.allclose(computed["N"], explicit_neighborhood(gates), atol=1e-13, rtol=0))
        self.assertTrue(np.allclose(computed["S"], explicit_neighborhood(gates, previous_shift=7), atol=1e-13, rtol=0))
        order = np.asarray((0, 4, 1, 5, 2, 6, 3, 7))
        self.assertTrue(np.allclose(computed["T"], explicit_neighborhood(gates[:, order]), atol=1e-13, rtol=0))
        self.assertTrue(np.allclose(computed["U"], explicit_neighborhood(gates, center=False), atol=1e-13, rtol=0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            variants(np.zeros((2, 7, 14, 14)))
        bad = np.zeros((1, 8, 14, 14))
        bad[0, 0, 0, 0] = 1.1
        with self.assertRaises(ValueError):
            variants(bad)


class TestA4Fit(unittest.TestCase):
    def test_one_coefficient_fit_and_gradient(self):
        o = np.asarray((-1.2, -0.8, -0.4, 0.4, 0.8, 1.2))
        z = np.asarray((1.0, 0.8, 1.1, -0.7, -1.2, -1.0))
        y = np.asarray((1, 1, 1, 0, 0, 0))
        fit = fit_beta(o, z, y)
        self.assertGreater(fit["beta"], 0)
        self.assertLessEqual(abs(fit["gradient_at_solution"]), 1e-9)
        self.assertAlmostEqual(float(np.mean((z-z.mean()) / z.std(ddof=0))), 0.0, places=14)
        self.assertAlmostEqual(float(np.std((z-z.mean()) / z.std(ddof=0))), 1.0, places=14)

    def test_negative_beta_and_constant_scale(self):
        o = np.asarray((-1.0, -0.5, 0.5, 1.0))
        z = np.asarray((1.0, 0.8, -0.8, -1.0))
        y = np.asarray((0, 0, 1, 1))
        negative = fit_beta(o, z, y)
        self.assertLess(negative["beta"], 0)
        constant = fit_beta(o, np.ones_like(o), y)
        self.assertEqual(constant["beta"], 0.0)
        self.assertTrue(constant["degenerate_scale"])


class TestIndependentAudit(unittest.TestCase):
    def test_audit_versions_include_baseline_and_all_registered_variants(self):
        self.assertEqual(VERSIONS, ("O", "N", "S", "T", "U", "I"))

    def test_auc_rank_handles_order_and_ties(self):
        self.assertEqual(auc_rank(np.asarray((0.0, 1.0)), np.asarray((2.0, 3.0))), 1.0)
        self.assertEqual(auc_rank(np.asarray((2.0, 3.0)), np.asarray((0.0, 1.0))), 0.0)
        self.assertEqual(auc_rank(np.asarray((0.0, 1.0)), np.asarray((1.0, 2.0))), 0.875)


class TestAdmittedRowOrder(unittest.TestCase):
    def test_global_layout_maps_to_sorted_development_rows(self):
        development = np.asarray((2, 5, 9, 14, 20), dtype=np.int64)
        layout = np.asarray(((20, 2), (9, 14), (5, 20)), dtype=np.int64)
        positions = panel_positions_in_sorted_rows(development, layout)
        np.testing.assert_array_equal(
            development[positions],
            layout,
        )
        with self.assertRaises(ValueError):
            panel_positions_in_sorted_rows(development, np.asarray(((3,),), dtype=np.int64))


class TestScoringBatchBoundaries(unittest.TestCase):
    def test_batches_never_cross_training_calibration_or_development(self):
        partitions = (
            list(range(0, 798)),
            list(range(1000, 1400)),
            list(range(2000, 4979)),
        )
        batches = list(partition_batches(partitions, batch_size=8))
        self.assertEqual([len(batch) for batch in batches[:100]][-1], 6)
        self.assertEqual([len(batch) for batch in batches[100:150]], [8] * 50)
        self.assertEqual([len(batch) for batch in batches[150:]], [8] * 372 + [3])
        boundaries = [set(partition) for partition in partitions]
        self.assertTrue(all(sum(set(batch) <= part for part in boundaries) == 1 for batch in batches))


class TestPilotResume(unittest.TestCase):
    def test_combined_gate_row_count_matches_three_inputs(self):
        self.assertEqual(EXPECTED_GATE_ROWS, 4177)

    def test_resume_reuses_only_identical_pilot_evidence(self):
        saved = {
            "101-H-i1d1-D": {
                "receipt_sha256": "abc",
                "gate_statistic_reconstruction_max_abs_difference": 0.0,
                "logit_replay_max_abs_difference": 0.0,
                "calibration_rank_flips": {"5_percent": 0, "1_percent": 0},
                "development_rank_flips": {"5_percent": 0, "1_percent": 0},
                "execution": {"status": "passed", "wall_seconds": 10.0},
            }
        }
        resumed = {
            "101-H-i1d1-D": {
                **saved["101-H-i1d1-D"],
                "execution": {"status": "reused", "wall_seconds": 0.0},
            }
        }
        self.assertTrue(pilot_cells_match(saved, resumed))
        resumed["101-H-i1d1-D"]["receipt_sha256"] = "changed"
        self.assertFalse(pilot_cells_match(saved, resumed))


if __name__ == "__main__":
    unittest.main()
