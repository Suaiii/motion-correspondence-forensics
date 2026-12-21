"""Synthetic checks of the pinned HEAD_B design without production artifacts."""

import json
import os
from pathlib import Path
import unittest

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from event_lag import paired_fit
from transfer_heads import fit_direction, score_head


ENDPOINTS = ((101, "i1d1"), (101, "i1d0"), (103, "i1d1"), (103, "i1d0"))
CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "research" / "records" / "2026-12-20-transfer" / "head_b.draft.json"
)


def config(seeds=(101, 103)):
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data["population"]["seeds"] = list(seeds)
    return data


def synthetic(count=10):
    rng = np.random.default_rng(465)
    rows = 2 * count
    latent = rng.normal(size=(rows, 6)) + np.arange(rows)[:, None] % 2 * 0.3
    A = latent @ rng.normal(size=(6, 56))
    Z = {
        endpoint: (latent[:, :rank] @ rng.normal(size=(rank, 256)) + rng.normal(size=256)).astype(np.float32)
        for endpoint, rank in zip(ENDPOINTS, (6, 4, 5, 3))
    }
    pairs = np.arange(rows).reshape(-1, 2)
    return A, Z, pairs


def native(source, **changes):
    fields = {
        "source": source, "native_width": 640, "native_height": 360,
        "native_fps": "30000/1001", "encoding_history": "known-first-encode",
    }
    return {**fields, **changes}


class TransferHeadsTest(unittest.TestCase):
    def test_common_rank_across_arms_and_seeds_with_fp32_roundoff(self):
        A, Z, pairs = synthetic()
        self.assertGreater(np.linalg.matrix_rank(Z[ENDPOINTS[-1]].astype(float)), 3)
        strata = [(native("camera"), native("generator"))] * len(pairs)
        first = fit_direction(A, Z, pairs, strata, config())
        result = first["primary"]
        self.assertEqual(first["k"], 3)
        self.assertEqual(first["k_sensitivity"], 3)
        self.assertEqual(first["rank"]["A56"]["rank"], 6)
        self.assertEqual([first["rank"]["Z256"][x]["rank"] for x in ENDPOINTS], [6, 4, 5, 3])
        self.assertEqual([head.n_weights for head in result["A"].values()], [3, 3])
        for endpoint in ENDPOINTS:
            self.assertEqual([head.n_weights for head in result["Z"][endpoint].values()], [3, 3])
            self.assertTrue(np.isfinite(score_head(result["Z"][endpoint]["Zk_pair_true"], Z[endpoint])).all())
        self.assertEqual(first["native"]["A"]["A56_pair_true"].n_weights, 56)
        self.assertEqual(first["native"]["Z"][ENDPOINTS[0]]["Z256_point"].n_weights, 256)
        self.assertEqual(set(first["penalty_sensitivity"]), {0.001, 0.02})
        self.assertFalse(np.allclose(
            first["penalty_sensitivity"][0.001]["A"]["Ak_point"].weights,
            first["penalty_sensitivity"][0.02]["A"]["Ak_point"].weights,
        ))
        self.assertTrue(first["pseudo_pair"]["qualified"])
        self.assertEqual(first["pseudo_pair"]["global_maps"], {})

    def test_rank_sensitivity_recomputes_the_direction_width(self):
        A, Z, pairs = synthetic()
        # Keep a second A singular value between tau and 2*tau.
        U, _, _ = np.linalg.svd(A - A.mean(0), full_matrices=False)
        A[:] = 0
        A[:, 0] = U[:, 0]
        A[:, 1] = 1.5e-5 * U[:, 1]
        result = fit_direction(A, Z, pairs, None, config())
        self.assertEqual((result["k"], result["k_sensitivity"]), (2, 1))
        self.assertEqual(result["rank_sensitivity"]["A"]["Ak_point"].n_weights, 1)
        self.assertEqual(result["rank_sensitivity"]["Z"][ENDPOINTS[-1]]["Zk_point"].n_weights, 1)
        self.assertLess(abs(result["primary"]["A"]["Ak_point"].weights[1]), 1e-3)
        A[:, 1] = 0
        A[:, 0] *= 1.5e-8 * np.sqrt(len(A))
        result = fit_direction(A, Z, pairs, None, config())
        self.assertEqual((result["k"], result["k_sensitivity"]), (1, 0))
        self.assertIsNone(result["rank_sensitivity"])

    def test_bad_readout_and_zero_rank_are_rejected(self):
        A, Z, pairs = synthetic(20)
        Z[ENDPOINTS[0]] = np.random.default_rng(3).normal(size=(40, 256)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "sigma_25 exceeds tau"):
            fit_direction(A, Z, pairs, None, config())
        Z[ENDPOINTS[0]] = np.ones((40, 256), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "zero common effective training rank"):
            fit_direction(A, Z, pairs, None, config())
        with self.assertRaisesRegex(ValueError, "both matched arms"):
            fit_direction(A, {key: Z[key] for key in ENDPOINTS[:1]}, pairs, None, config())
        broken = pairs.copy()
        broken[0, 1] = broken[1, 1]
        with self.assertRaisesRegex(ValueError, "cover every local training row once"):
            fit_direction(A, Z, broken, None, config())

    def test_distinct_objectives_and_ridge_bridges_against_direct_calculations(self):
        A, Z, pairs = synthetic()
        # Randomized global row order makes a block/alternating column assumption fail.
        order = np.random.default_rng(113).permutation(len(A))
        A, Z, pairs = A[order], {key: value[order] for key, value in Z.items()}, np.argsort(order)[pairs]
        result = fit_direction(A, Z, pairs, None, config())
        centered = A - A.mean(0)
        scale = np.linalg.svd(centered, compute_uv=False)[0] / np.sqrt(len(A))
        coords = centered / scale
        real, fake = pairs.T
        point, paired = np.r_[-coords[real], coords[fake]], coords[fake] - coords[real]
        for name, design in (("A56_point", point), ("A56_pair_true", paired)):
            head = result["native"]["A"][name]
            fitted = head.weights * scale
            margin = design @ fitted
            gradient = -(design.T @ (1 / (1 + np.exp(margin)))) / len(design) + 0.01 * fitted
            self.assertLess(np.max(np.abs(gradient)), 1e-9)
            expected_loss = np.logaddexp(0, -margin).mean() + 0.005 * (fitted @ fitted)
            self.assertAlmostEqual(head.loss, expected_loss, places=13)
            np.testing.assert_allclose(score_head(head, A), coords @ fitted, atol=1e-13)
        native_heads = result["native"]["A"]
        self.assertFalse(np.allclose(native_heads["A56_point"].weights, native_heads["A56_pair_true"].weights))

        legacy = result["historical"]["A56_event_lag_pair_ridge"]
        legacy_reference = paired_fit(A[real], A[fake], 0.1)
        np.testing.assert_array_equal(legacy.weights, legacy_reference)
        np.testing.assert_allclose(score_head(legacy, A), A @ legacy_reference, atol=1e-13)
        ridge = result["historical"]["A56_matched_penalty_pair_ridge"]
        target = np.ones(len(paired))
        reference, *_ = np.linalg.lstsq(
            np.vstack((paired, np.sqrt(0.01 * len(paired)) * np.eye(A.shape[1]))),
            np.r_[target, np.zeros(A.shape[1])], rcond=None,
        )
        np.testing.assert_allclose(score_head(ridge, A), coords @ reference, atol=1e-12)

    def test_pseudo_pair_preserves_strata_and_unknowns_and_is_canonical(self):
        A, Z, pairs = synthetic()
        camera, generator = native("camera"), native("generator")
        strata = [
            (camera, generator), (camera, generator), (camera, generator),
            (camera, native("generator", native_fps="24/1")),
            (camera, native("generator", native_fps=24)),
            (camera, native("generator", native_width=1280)),
            (camera, {"source": "generator", "width": 640, "height": 360, "fps": 24}),
            (camera, native("generator", encoding_history="unknown")),
            (camera, native("unknown")),
            None,
        ]
        ids = [f"ancestor-{10 - i:02}" for i in range(len(pairs))]
        result = fit_direction(A, Z, pairs, strata, config(), ancestor_ids=ids)
        pseudo = result["pseudo_pair"]
        self.assertFalse(pseudo["qualified"])
        self.assertEqual(pseudo["status"], "conditioned_effect_unresolved")
        self.assertEqual(pseudo["deranged_fraction"], 0.5)
        self.assertEqual(set(pseudo["missing_positions"]), {6, 7, 8, 9})
        self.assertEqual(pseudo["singleton_positions"], [5])
        shuffled = np.random.default_rng(2).permutation(len(pairs))
        second = fit_direction(
            A, Z, pairs[shuffled], [strata[i] for i in shuffled], config(),
            ancestor_ids=[ids[i] for i in shuffled],
        )["pseudo_pair"]
        for seed, mapping in pseudo["conditioned_maps"].items():
            np.testing.assert_array_equal(mapping[:, 0], pairs[:, 0])
            np.testing.assert_array_equal(np.sort(mapping[:3, 1]), pairs[:3, 1])
            np.testing.assert_array_equal(np.sort(mapping[3:5, 1]), pairs[3:5, 1])
            self.assertTrue(np.all(mapping[:5, 1] != pairs[:5, 1]))
            np.testing.assert_array_equal(mapping[5:], pairs[5:])
            np.testing.assert_array_equal(mapping, second["conditioned_maps"][seed][np.argsort(shuffled)])
            global_mapping = pseudo["global_maps"][seed]
            self.assertTrue(np.all(global_mapping[:, 1] != pairs[:, 1]))
            np.testing.assert_array_equal(np.sort(global_mapping[:, 1]), pairs[:, 1])
            global_head = pseudo["global_heads"][seed]["A"]["Ak_pair_pseudo"]
            scores = score_head(global_head, A)
            self.assertFalse(np.allclose(scores, score_head(result["primary"]["A"]["Ak_pair_true"], A)))

        missing = fit_direction(A, Z, pairs, None, config())["pseudo_pair"]
        self.assertEqual(missing["deranged_fraction"], 0)
        self.assertFalse(missing["qualified"])
        for mapping in missing["conditioned_maps"].values():
            np.testing.assert_array_equal(mapping, pairs)

    def test_fit_consumes_only_the_caller_training_fold(self):
        A, Z, pairs = synthetic()
        train_pairs, holdout_pairs = pairs[:7], pairs[7:]
        train_rows, holdout_rows = train_pairs.ravel(), holdout_pairs.ravel()
        train_z = {key: val[train_rows] for key, val in Z.items()}
        local_pairs = np.arange(len(train_rows)).reshape(-1, 2)
        result = fit_direction(A[train_rows], train_z, local_pairs, None, config())
        head = result["primary"]["A"]["Ak_pair_true"]
        np.testing.assert_allclose(head.center, A[train_rows].mean(0))
        before = score_head(head, A[holdout_rows])
        A[holdout_rows] += 30
        repeated = fit_direction(A[train_rows], train_z, local_pairs, None, config())
        np.testing.assert_array_equal(head.weights, repeated["primary"]["A"]["Ak_pair_true"].weights)
        self.assertFalse(np.allclose(score_head(head, A[holdout_rows]), before))


if __name__ == "__main__":
    unittest.main()
