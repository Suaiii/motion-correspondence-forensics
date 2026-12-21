import json
from pathlib import Path
import unittest

import numpy as np

from transfer_eval import ARMS, DIRECTIONS, _resampled_cuts, evaluate


ROOT = Path(__file__).resolve().parents[2]
REGISTERED = ROOT / "research/records/2026-12-21-transfer-controls/config.json"
DRAFT = ROOT / "research/records/2026-12-20-transfer/head_b.draft.json"
HISTORICAL = ("A56_event_lag_pair_ridge", "A56_matched_penalty_pair_ridge", "Z256_b6_point")


def config(draws=None):
    path = REGISTERED if REGISTERED.is_file() else DRAFT
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if draws is not None:
        cfg["evaluation"]["bootstrap"]["draws"] = draws
    return cfg


def synthetic_panel(direction, seen_hits, unseen_hits, *, fpr_start=0, unseen_start=0):
    dev = np.full((14, 3, 993), -1.0)
    seen = 1 if direction == "H" else 2
    dev[:, 0, fpr_start:fpr_start + 45] = 1.0
    dev[:, seen, :seen_hits] = 1.0
    dev[:, 3 - seen, unseen_start:unseen_start + unseen_hits] = 1.0
    return np.zeros((14, 400)), dev


def scores_fixture(pseudo_ok=True):
    scores = {}
    for arm in ARMS:
        for direction in DIRECTIONS:
            continuous = arm == "i1d0"
            offset = 50 if direction == "W" else 0
            counts = {
                "O": 270 if continuous else 140, "Ak_point": 100, "Ak_pair_true": 230,
                "Zk_point": 95 if continuous else 110, "Zk_pair_true": 170 if continuous else 150,
                "A56_point": 110, "A56_pair_true": 220,
                "Z256_point": 115, "Z256_pair_true": 130,
                **dict.fromkeys(HISTORICAL, 115),
            }
            for variant in ("rank2", "low", "high"):
                counts.update({f"Ak_pair_true_{variant}": 190, f"Zk_pair_true_{variant}": 140,
                               f"Ak_point_{variant}": 110, f"Zk_point_{variant}": 100})
            for rep in ("Ak", "Zk"):
                for i, count in enumerate((60, 70, 80, 110, 160)):
                    counts[f"{rep}_pair_pseudo_{i}"] = count
                    if not pseudo_ok:
                        counts[f"{rep}_pair_global_{i}"] = 25 + 5 * i
            for method, count in counts.items():
                candidate = method == "Ak_pair_true"
                scores[arm, direction, method] = synthetic_panel(
                    direction, 300 + offset, count + offset,
                    fpr_start=3 if candidate else 0, unseen_start=2 if candidate else 0)
    return scores


class TestTransferEvaluation(unittest.TestCase):
    def test_full_protocol_direction_exchange_and_sensitivity(self):
        result = evaluate(scores_fixture(), config(), True)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["bootstrap"]["draws"], 4000)
        self.assertEqual(result["bootstrap"]["resampling_order"],
                         ["dev_ancestor", "endpoint_seed", "calibration_real"])
        methods = result["methods"]["i1d1"]
        h, w = (methods[d]["Ak_pair_true"] for d in DIRECTIONS)
        self.assertAlmostEqual(h["primary"]["seen_recall"], 300 / 989)
        self.assertAlmostEqual(w["primary"]["seen_recall"], 350 / 989)
        self.assertAlmostEqual(h["primary"]["unseen_recall"], 230 / 989)
        self.assertAlmostEqual(w["primary"]["unseen_recall"], 280 / 989)
        self.assertAlmostEqual(w["nested_993"]["unseen_recall"], 280 / 993)
        self.assertEqual(w["per_seed"][0]["calibration"], {"cut": 0., "ties": 400, "strictly_above": 0})
        self.assertEqual(h["per_seed"][0]["exchange_vs_O"],
                         {"denominator_per_role": 989, "false_positives_added": 3,
                          "false_positives_removed": 3, "unseen_misses_recovered": 92,
                          "unseen_misses_added": 2})
        macro = methods["macro"]["Ak_pair_true"]
        self.assertEqual(macro["exchange_vs_O"]["denominator_per_role"], 989 * 14 * 2)
        self.assertAlmostEqual(macro["primary"]["unseen_recall"], 255 / 989)
        for name in (*HISTORICAL, "Ak_point_low", "Zk_point_high", "Ak_point_rank2"):
            self.assertIn(name, methods["macro"])
            self.assertNotIn("bootstrap", methods["macro"][name])
        comparisons = result["comparisons"]
        self.assertAlmostEqual(comparisons["i1d1"]["ancestor_Ak"]["macro"]["primary"]["unseen_recall"], 134 / 989)
        self.assertAlmostEqual(comparisons["i1d0"]["candidate_vs_original"]["macro"]["primary"]["unseen_recall"], -40 / 989)
        self.assertAlmostEqual(comparisons["i1d1"]["interaction"]["macro"]["primary"]["unseen_recall"], 90 / 989)
        self.assertAlmostEqual(comparisons["matched_arms"]["matched_arm_Zk_pairing_interaction"]
                               ["macro"]["primary"]["unseen_recall"], -35 / 989)
        interval = comparisons["i1d1"]["candidate_vs_original"]["macro"]["bootstrap"]
        self.assertEqual(set(interval["fixed_threshold"]), {"unseen_recall"})
        self.assertEqual(interval["fixed_threshold"], interval["resampled_calibration"])
        self.assertTrue(result["decisions"]["deployment"]["pass"])
        self.assertTrue(result["decisions"]["ancestor_pairing"]["i1d1"]["pass"])
        self.assertTrue(result["decisions"]["interaction"]["i1d1"]["pass"])
        self.assertEqual(result["decisions"]["representation_status"], "both_arms")
        self.assertFalse(result["decisions"]["scientific_advancement"]["pass"])

    def test_strict_cut_and_fractional_ties(self):
        scores = scores_fixture()
        cal, dev = scores["i1d1", "W", "Z256_b6_point"]
        cal[:, -20:] = 1
        dev[:, 0] = 0
        dev[:, 1, :200] = 1
        dev[:, 1, 200:500] = 0
        dev[:, 1, 500:] = -1
        result = evaluate(scores, config(71), True)["methods"]["i1d1"]["W"]["Z256_b6_point"]
        self.assertEqual(result["per_seed"][0]["calibration"], {"cut": 0., "ties": 380, "strictly_above": 20})
        self.assertEqual(result["primary"]["actual_fpr"], 0)
        self.assertAlmostEqual(result["primary"]["unseen_recall"], 200 / 989)
        self.assertAlmostEqual(result["primary"]["equal_fpr_unseen_recall"], (200 + 0.05 * 300) / 989)
        self.assertAlmostEqual(result["primary"]["unseen_auroc"], (200 + 0.5 * 300) / 989)

    def test_coverage_failure_and_direction_gate(self):
        scores = scores_fixture(False)
        # A harmful W direction can coexist with a positive macro.
        scores["i1d1", "W", "Ak_pair_true"] = synthetic_panel("W", 350, 175)
        del scores["i1d0", "W", "Ak_pair_true_rank2"]
        result = evaluate(scores, config(103), False)
        checks = result["decisions"]["deployment"]["checks"]
        self.assertTrue(checks["macro_unseen"]["pass"])
        self.assertFalse(checks["W_unseen"]["pass"])
        self.assertEqual(result["decisions"]["deployment"]["action"], "retain_B4_D")
        self.assertEqual(result["decisions"]["representation_status"], "failed")
        self.assertIsNone(result["decisions"]["representation_pair"]["i1d0"]["checks"]
                          ["twice_rank_threshold"]["value"])
        self.assertIn(["i1d0", "W", "Ak_pair_true_rank2"], result["missing_sensitivity_cells"])
        self.assertEqual(result["decisions"]["ancestor_pairing"]["i1d1"]["status"], "unresolved_coverage")
        for name in ("ancestor_Ak", "global_Ak", "ancestor_Zk", "global_Zk"):
            contrast = result["comparisons"]["i1d1"][name]
            self.assertFalse(contrast["inference_eligible"])
            self.assertNotIn("bootstrap", contrast["macro"])
        del scores["i1d0", "W", "Zk_pair_global_4"]
        with self.assertRaisesRegex(ValueError, "Zk_pair_global_4"):
            evaluate(scores, config(11), False)

    def test_calibration_gate_can_fail_with_positive_fixed_interval(self):
        scores = scores_fixture()
        for arm in ARMS:
            for direction, unseen in (("H", 2), ("W", 1)):
                cal, dev = scores[arm, direction, "Ak_pair_true"]
                cal[:, -20:] = 1
                dev[:, unseen, 989:] = 1
        result = evaluate(scores, config(501), True)
        candidate = result["methods"]["i1d1"]["H"]["Ak_pair_true"]
        self.assertAlmostEqual(candidate["primary"]["unseen_recall"], 230 / 989)
        self.assertAlmostEqual(candidate["nested_993"]["unseen_recall"], 234 / 993)
        gate = result["decisions"]["deployment"]
        self.assertTrue(gate["checks"]["fixed_ci_lower"]["pass"])
        self.assertTrue(gate["checks"]["nested_993"]["pass"])
        self.assertFalse(gate["checks"]["resampled_calibration"]["pass"])
        self.assertFalse(gate["pass"])

    def test_shared_bootstrap_against_expanded_resamples(self):
        cfg = config(101)
        scores = scores_fixture()
        generator = np.random.default_rng(97)
        # Change O and Z across direction, arm and seed so an unpaired redraw
        # cannot reproduce either the threshold interval or the interaction.
        for arm in ARMS:
            for direction in DIRECTIONS:
                for method in ("O", "Zk_point", "Zk_pair_true"):
                    cal = generator.integers(-6, 9, size=(14, 400)).astype(float)
                    dev = generator.integers(-6, 11, size=(14, 3, 993)).astype(float)
                    scores[arm, direction, method] = cal, dev
        result = evaluate(scores, cfg, True)
        rng = np.random.default_rng(20261220)
        dev, seeds, cal = [
            [np.repeat(np.arange(n), row)
             for row in rng.multinomial(n, np.full(n, 1 / n), size=101)]
            for n in (989, 14, 400)
        ]
        contrasts = [
            ("i1d1", "candidate_vs_original", {("i1d1", "Ak_pair_true"): 1, ("i1d1", "O"): -1}),
            ("matched_arms", "matched_arm_Zk_pairing_interaction",
             {("i1d1", "Zk_pair_true"): 1, ("i1d1", "Zk_point"): -1,
              ("i1d0", "Zk_pair_true"): -1, ("i1d0", "Zk_point"): 1}),
        ]
        for arm_group, name, terms in contrasts:
            actual = result["comparisons"][arm_group][name]["macro"]["bootstrap"]
            for mode in ("fixed_threshold", "resampled_calibration"):
                expected = []
                for dev_idx, seed_idx, cal_idx in zip(dev, seeds, cal):
                    delta = 0
                    for (arm, method), weight in terms.items():
                        for direction, role in (("H", 2), ("W", 1)):
                            c, d = scores[arm, direction, method]
                            rows = c[seed_idx]
                            if mode == "resampled_calibration":
                                rows = rows[:, cal_idx]
                            cut = np.sort(rows, axis=1)[:, -21]
                            decisions = d[seed_idx, role][:, dev_idx] > cut[:, None]
                            delta += weight * decisions.mean() / 2
                    expected.append(delta)
                values = actual[mode]["unseen_recall"]
                np.testing.assert_allclose(values["ci"], np.quantile(expected, [.025, .975]), atol=1e-14)
                self.assertAlmostEqual(values["bootstrap_mean"], np.mean(expected), places=14)

    def test_calibration_rank_fallback_and_input_validation(self):
        cal = np.arange(400, dtype=np.float64)
        counts = np.zeros((2, 400), dtype=np.int16)
        counts[0, 3] = 380
        counts[0, 399] = 20
        counts[1, 399] = 400
        np.testing.assert_array_equal(_resampled_cuts(cal, counts, 21), [3, 399])
        scores = scores_fixture()
        cal, dev = scores["i1d0", "H", "O"]
        dev[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite float64"):
            evaluate(scores, config(11), True)
        dev[0, 0, 0] = 0
        cfg = config(11)
        cfg["population"]["directions"].reverse()
        with self.assertRaisesRegex(ValueError, "training directions H/W"):
            evaluate(scores, cfg, True)


if __name__ == "__main__":
    unittest.main()
