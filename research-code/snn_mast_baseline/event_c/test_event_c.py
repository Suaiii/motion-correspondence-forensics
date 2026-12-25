import unittest

import numpy as np

from contract import fit, score
from bootstrap import paired_bootstrap
from evaluate import ALL_ARMS, ALL_VIEWS, collect_endpoint_inventory, required_endpoint_keys
from metrics import (auc, classifications, equal_fpr_recall, paired_contrasts,
                     paired_transition, percentile_interval, rescue_counts, threshold)


class MetricsTests(unittest.TestCase):
    def test_frozen_threshold_uses_51st_descending_and_strict_greater(self):
        values = np.arange(1000, dtype=np.float64)
        cut = threshold(values, .05)
        self.assertEqual(cut, 949.0)
        self.assertEqual(int(np.count_nonzero(values > cut)), 50)
        self.assertEqual(int(np.count_nonzero(values == cut)), 1)
        tied = np.array([4., 3., 3., 2.])
        cut2 = threshold(tied, .25)
        self.assertEqual(cut2, 3.)
        self.assertEqual(int(classifications(tied, cut2).sum()), 1)

    def test_auc_half_ties_matches_pairwise_definition(self):
        real = np.array([0., 1., 1., 4.])
        fake = np.array([1., 2., 4.])
        brute = np.mean([(np.count_nonzero(real < f) + .5 * np.count_nonzero(real == f)) / len(real)
                         for f in fake])
        self.assertAlmostEqual(auc(real, fake), brute, places=15)

    def test_equal_fpr_interpolates_ties(self):
        real = np.array([4., 3., 3., 3., 2.])
        fake = np.array([3., 2., 5., 3.])
        got = equal_fpr_recall(real, fake, .4)
        # Budget 2: one real is above 3 and one of three tied reals is taken.
        self.assertAlmostEqual(got, (1. + 2. / 3.) / 4.)

    def test_paired_transition_has_integer_partition(self):
        out = paired_transition(
            np.array([0., 2., 2., 0.]), np.array([0., 0., 2., 2.]),
            ["a", "b", "c", "d"], np.array([0, 0, 1, 1]), 1.)
        self.assertEqual(out["real"], {"both_correct": 1, "new_false_positive": 0,
                                        "corrected_false_positive": 1, "both_wrong": 0, "n": 2})
        self.assertEqual(out["fake"], {"both_correct": 1, "new_false_negative": 0,
                                        "corrected_false_negative": 1, "both_wrong": 0, "n": 2})

    def test_rescue_uses_separate_frozen_cutoffs(self):
        out = rescue_counts(np.array([2., 0., 0., 2.]), np.array([0., 2., 0., 2.]),
                            np.array([0., 2., 2., 0.]), np.array([1, 1, 0, 0]),
                            1., 1., 1.)
        self.assertEqual(out["semantic_only_correct_fake"], 1)
        self.assertEqual(out["temporal_only_correct_fake"], 1)
        self.assertEqual(out["fusion_new_false_negative"], 1)
        self.assertEqual(out["fusion_new_false_positive"], 1)

    def test_same_seed_contrasts(self):
        cells = {17: {"clean": {"OD": .4, "OC": .3, "SD": .5, "SC": .4,
                                "TD": .6, "TC": .45}}}
        out = paired_contrasts(cells)[17]["clean"]
        self.assertAlmostEqual(out["TD_minus_SD"], .1)
        self.assertAlmostEqual(out["TC_minus_SC"], .05)
        self.assertAlmostEqual(out["I"], .05)

    def test_interval(self):
        self.assertTrue(np.allclose(percentile_interval(np.arange(101.)), [2.5, 97.5]))


class ReferenceFitTests(unittest.TestCase):
    def test_regularized_logistic_fit_converges_and_is_finite(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(600, 8))
        y = (x[:, 0] - .7 * x[:, 1] + .1 * rng.normal(size=600) > 0.).astype(float)
        model, diagnostic = fit(x, y, {
            "L2_mean_bce": .001, "newton_max_iter": 40,
            "max_gradient": 1e-8, "std_floor": 1e-6,
        })
        predictions = score(x, model)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertLessEqual(diagnostic["max_abs_grad"], 1e-8)
        self.assertGreater(auc((predictions[y == 0]), predictions[y == 1]), .98)


class BootstrapTests(unittest.TestCase):
    def _fixture(self):
        sources = ["kinetics400", *[
            "Crafter", "Gen2", "HotShot", "Lavie", "ModelScope",
            "MoonValley", "MorphStudio", "Show_1", "Sora"
        ]]
        rows = {}
        for source in sources:
            for index in range(2):
                sid = f"{source}-{index}"
                label = 0 if source == "kinetics400" else 1
                rows[sid] = {
                    "sample_id": sid, "ancestor_id": f"a-{source}-{index}",
                    "expected_sha256": f"sha-{source}-{index}", "label": label,
                    "generator": None if label == 0 else source,
                    "real_source": source if label == 0 else None,
                    "split": "development_test",
                }
        for index in range(2):
            sid = f"cal-{index}"
            rows[sid] = {
                "sample_id": sid, "ancestor_id": f"a-cal-{index}",
                "expected_sha256": f"sha-cal-{index}", "label": 0,
                "generator": None, "real_source": "kinetics400",
                "split": "calibration",
            }
        pack = {"rows": rows}
        clean, crf = pack, {"rows": {sid: dict(row) for sid, row in rows.items()
                                     if row["split"] == "development_test"}}
        values, semantic, fit_meta = {}, {"clean": {}, "crf32": {}}, {}
        arms = ("OD", "OC", "SD", "SC", "TD", "TC")
        seeds = (17, 29, 43)
        for sid in rows:
            semantic["clean"][sid] = 0.1 if rows[sid]["label"] == 0 else 0.9
            semantic["crf32"][sid] = semantic["clean"][sid]
        for seed in seeds:
            for arm in arms:
                values[(seed, arm)] = {}
                for view in ("clean", "crf32"):
                    values[(seed, arm)][view] = {
                        sid: (0.2 + 0.01 * seed / 100. + (0.6 if rows[sid]["label"] else 0.))
                        for sid in rows
                    }
                values[(seed, arm)]["__raw_cutoffs"] = {"5pct": .5}
                values[(seed, arm)]["__fusion_cutoffs"] = {"5pct": .5}
                fit_meta[(seed, arm)] = {"fusion": {
                    "semantic_mean": .1, "semantic_std": 1.,
                    "temporal_mean": .2, "temporal_std": 1.,
                }}
        return clean, crf, values, semantic, fit_meta

    def test_paired_bootstrap_shapes_and_intervals(self):
        fixture = self._fixture()
        out = paired_bootstrap(*fixture, draws=16, seed=123)
        self.assertEqual(out["draws"], 16)
        self.assertEqual(out["calibration_resampled"], False)
        self.assertIn("I", out["estimands"]["raw"]["clean"])
        interval = out["estimands"]["raw"]["crf32"]["I"]["interval95"]
        self.assertEqual(len(interval), 2)
        self.assertTrue(np.isfinite(interval).all())
        recal = paired_bootstrap(*fixture, draws=8, seed=123, recalibrate=True)
        self.assertTrue(recal["calibration_resampled"])
        self.assertTrue(np.isfinite(
            recal["estimands"]["fusion"]["crf32"]["I"]["interval95"]).all())

    def test_bootstrap_rejects_identity_mismatch(self):
        clean, crf, values, semantic, fit_meta = self._fixture()
        crf["rows"]["Crafter-0"]["expected_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            paired_bootstrap(clean, crf, values, semantic, fit_meta, draws=4)

    def test_same_view_has_zero_persistence_with_nonconstant_interaction(self):
        clean, crf, values, semantic, fit_meta = self._fixture()
        for (seed, arm), scores in values.items():
            for v in ("clean","crf32"):
                # Only the discrete history arm misses one of the two Crafter clips.
                # Real errors deliberately differ, and must not enter held-source means.
                if arm=="TD":
                    scores[v]["Crafter-1"] = -1.
                    scores[v]["kinetics400-0"] = 1.
        for recalibrate in (False,True):
            result = paired_bootstrap(clean,crf,values,semantic,fit_meta,draws=90,
                                      seed=999,chunk_size=13,recalibrate=recalibrate)
            for kind in ("raw","fusion"):
                estimates=result["estimands"][kind]
                self.assertEqual(estimates["P_I_crf_minus_clean_common"]["interval95"],[0.,0.])
                self.assertAlmostEqual(estimates["clean"]["I"]["point"],-1/18)
                self.assertLess(*estimates["clean"]["I"]["interval95"])


class ContractCoverageTests(unittest.TestCase):
    def test_full_endpoint_matrix_is_27_models_by_four_views(self):
        self.assertEqual(len(ALL_ARMS), 9)
        self.assertEqual(len(ALL_VIEWS), 4)
        self.assertEqual(len(required_endpoint_keys()), 108)

    def test_inventory_reports_single_missing_endpoint(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            seed, arm, view = required_endpoint_keys()[0]
            folder = run_dir / "train" / f"seed{seed}" / arm
            folder.mkdir(parents=True)
            (folder / f"{view}.npz").write_bytes(b"endpoint")
            (folder / f"{view}.ready.json").write_bytes(b"ready")
            missing, hashes = collect_endpoint_inventory(run_dir)
            self.assertEqual(len(missing), 107)
            self.assertEqual(len(hashes), 1)


if __name__ == "__main__":
    unittest.main()
