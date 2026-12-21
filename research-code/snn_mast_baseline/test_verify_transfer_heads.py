"""Synthetic checks for the independent HEAD_B verifier."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import verify_transfer_heads as audit

np = audit.np


class TransferAuditTests(unittest.TestCase):
    def test_primary_layout_uses_columns_and_appends_only_the_nested_tail(self):
        rows = []

        def group(split, ancestor, roles):
            indices = []
            for role in roles:
                idx = len(rows)
                indices.append(idx)
                sample_id = f"{ancestor}:{role}"
                rows.append({"split": split, "ancestor_id": ancestor, "archive_role": role,
                             "label": int(role != "real"), "sample_id": sample_id,
                             "expected_sha256": hashlib.sha256(sample_id.encode()).hexdigest()})
            return indices

        train = [group("train", f"train{i}", audit.ROLES) for i in range(4)]
        cal = [group("calibration", f"cal{i}", ["real"])[0] for i in range(3)]
        nested = np.array([group("development_test", f"dev{i}", audit.ROLES)
                           for i in range(993)]).T
        drop = [0, 43, 201, 991]
        main = np.delete(nested, drop, axis=1)[:, ::-1]
        dev = nested.T.ravel()[::-1]
        source = {"cal": cal, "dev": dev, "layouts": {"989": main, "993": nested}}
        pop = {"calibration_real_count": 3, "train_ancestors_per_direction": 4}
        _, dev_axis, layout, positions, pools = audit.join_rows(rows, source, pop)
        np.testing.assert_array_equal(layout, np.column_stack((main, nested[:, drop])))
        np.testing.assert_array_equal(dev_axis[positions], layout)
        np.testing.assert_array_equal(pools["W"]["rows"][pools["W"]["fake"]],
                                      np.array(train)[:, 2])
        rows[int(dev[0])]["expected_sha256"] = rows[0]["expected_sha256"]
        with self.assertRaisesRegex(audit.AuditError, "Cross-split expected_sha256"):
            audit.join_rows(rows, source, pop)

    def test_a56_and_rank(self):
        rng = np.random.default_rng(812)
        raw = rng.normal(size=(4, 8, 7, 14, 14)).astype(np.float32)
        raw[0, :, 0] = 2
        frames = raw[:, 2:].reshape(4, 6, 7, 196).astype(np.float64)
        mean, std = frames.mean(-1), frames.std(-1)
        standard = (frames - mean[..., None]) / np.maximum(std[..., None], 1e-8)
        moments = np.concatenate([mean, std, (standard ** 3).mean(-1), (standard ** 4).mean(-1)], axis=-1)
        expected = np.column_stack((moments.mean(1), moments.std(1)))
        np.testing.assert_allclose(audit.amplitude(raw, np.arange(4)), expected, rtol=1e-14, atol=1e-14)
        z = (rng.normal(size=(90, 3)) @ rng.normal(size=(3, 256))).astype(np.float32)
        settings = {"absolute_rms_floor": 1e-8, "relative_floor": 1e-5, "roundoff_multiplier": 32,
                    "rank_threshold_sensitivity_multiplier": 2}
        self.assertEqual(audit.spectrum(z, settings)[4], [3, 3])

    def test_optimization_agrees_with_scalar_bisection_for_both_objectives(self):
        for paired, raw in ((False, [[0.2], [0.6], [1.3], [-0.4]]),
                            (True, [[0.2], [0.6], [-1.1], [1.4]])):
            margins = np.array(raw)
            for penalty in (0.001, 0.005, 0.02):
                left, right = -100, 100
                for _ in range(65):
                    mid = (left + right) / 2
                    grad = 2 * penalty * mid - np.mean(margins / (1 + np.exp(margins * mid)))
                    if grad > 0:
                        right = mid
                    else:
                        left = mid
                weights, info = audit.logistic_fit(margins, penalty, paired)
                self.assertAlmostEqual(weights[0], (left + right) / 2, places=9)
                self.assertLess(info[1], 2.1e-12)

    def test_cut_ties_and_joint_redraw(self):
        cal = np.array([[8.0, 5.0, 5.0, 3.0], [8.0, 5.0, 5.0, 3.0]])
        dev = np.array([[[6, 4, 4, 1], [6, 6, 5, 1], [6, 5, 4, 1]]] * 2, dtype=float)
        points, hits, cuts = audit.point_values(cal, dev, seen=1, rank=2, target=0.5)
        np.testing.assert_array_equal(cuts, [5, 5])
        np.testing.assert_allclose(points[:, :4], [[0.25, 0.50, 0.25, 0.625]] * 2)
        dc = np.array([[0, 1, 0, 3], [4, 0, 0, 0], [0, 1, 3, 0]])
        sc = np.array([[1, 1], [2, 0], [0, 2]])
        cc = np.array([[0, 1, 0, 3], [2, 0, 1, 1], [0, 2, 0, 2]])
        np.testing.assert_array_equal(audit.fixed_draws(hits[:, 2], dc.astype(float), sc), [0, 1, 0])
        np.testing.assert_array_equal(audit.redrawn_threshold_rates(cal, dev[:, 2], dc, sc, cc, 2), [0.25, 0, 0])

    def test_primary_prediction_tolerance_still_fails_fixed_decision_flip(self):
        cal = np.tile(np.arange(400, dtype=float), (14, 1))
        dev = np.full((14, 3, 993), 379.0)
        primary = {("i1d1", "H", "Ak_point"): (cal, dev)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.npz"
            name = "i1d1__H__Ak_point"
            np.savez(path, **{f"{name}__cal": cal, f"{name}__dev": dev + 1e-8})
            row = audit.compare_predictions(path, primary, rank=21)[name]
        self.assertEqual(row["dev_decision_disagreements"], dev.size)
        self.assertFalse(row["pass"])

    def test_receipt_bootstrap_and_deployment_stop(self):
        path = (Path(__file__).resolve().parents[2] / "research/records/2026-12-20-transfer"
                / "head_b.draft.json")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["evaluation"]["bootstrap"]["draws"] = 20
        cal = np.tile(np.arange(400, dtype=float), (14, 1))
        dev = np.full((14, 3, 993), 1.0)
        stronger = dev.copy()
        stronger[:, 1:, :] = 500
        primary = {(a, d, m): (cal, stronger if m == "Ak_pair_true" else dev)
                   for a in audit.ARMS for d in audit.DIRECTIONS for m in audit.METHODS}
        result = audit.analyze(primary, {}, cfg)
        macro = result["contrasts"]["i1d1"]["candidate_vs_original"]["macro"]
        self.assertEqual(macro["fixed_unseen_ci"], [1.0, 1.0])
        self.assertTrue(result["stops"]["deployment_pass"])
        self.assertFalse(result["stops"]["representation_pair"]["i1d1"]["pass"])
        self.assertFalse(result["stops"]["ancestor_pairing"]["i1d1"]["pass"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
