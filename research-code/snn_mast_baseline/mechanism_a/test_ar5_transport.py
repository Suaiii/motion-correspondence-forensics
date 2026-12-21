import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ar5_transport import CELLS, IDENTITY, YX, TransportDetector, match_pairs, sham_field
from model import Detector


SETTINGS = dict(radius=2, max_mae_levels=24, texture_min_levels=4, gap_min_levels=1, ratio_max=.8)


class TransportTests(unittest.TestCase):
    def test_stationary_translation_edge_and_occlusion(self):
        rng = np.random.default_rng(22)
        landscape = rng.random((224, 224 + 7 * 16), dtype=np.float32)
        stationary = np.repeat(landscape[None, :, :224], 8, axis=0)
        positions, valid, _, _ = match_pairs(stationary, SETTINGS)
        self.assertTrue(valid.all())
        np.testing.assert_equal(positions, np.broadcast_to(IDENTITY, positions.shape))
        moved = np.stack([landscape[:, (7 - t)*16:(7 - t)*16 + 224] for t in range(8)])
        positions, valid, _, _ = match_pairs(moved, SETTINGS)
        interior = YX[:, 1] > 0
        self.assertTrue(valid[:, interior].all())
        self.assertFalse(valid[:, ~interior].any())
        np.testing.assert_equal(positions[:, interior], np.broadcast_to(IDENTITY[interior] - 1, (6, 182)))
        np.testing.assert_equal(positions[:, ~interior], np.broadcast_to(IDENTITY[~interior], (6, 14)))
        moved[3, 32:48, 32:48] = 0
        pos, valid, _, _ = match_pairs(moved, SETTINGS)
        self.assertFalse(valid[1, 30])
        self.assertEqual(pos[1, 30], 30)
        self.assertFalse(valid[2, 31])
        sham = sham_field(positions, "demo", "fixed")
        np.testing.assert_equal(sham, sham_field(positions, "demo", "fixed"))
        np.testing.assert_equal(sham == IDENTITY, positions == IDENTITY)
        np.testing.assert_equal(np.square(YX[sham] - YX).sum(-1),
                                np.square(YX[positions] - YX).sum(-1))
        self.assertTrue(np.all(sham[:, interior] != positions[:, interior]))

    def test_first_steps_and_known_moving_history(self):
        model = TransportDetector(True, True)
        projected = torch.zeros(1, 8, 7, 1, 14, 14)
        base = torch.arange(CELLS).reshape(14, 14)
        shift = base.roll(1, dims=-1).reshape(1, 1, CELLS).expand(1, 6, CELLS)
        for t in range(1, 8):
            projected[:, t, 0, 0, 6, t] = .4
        ordinary = model.input_dynamics(projected)
        model._history_positions = shift
        moving = model.input_dynamics(projected)
        canonical = torch.stack([projected[:, t].roll(1-t, dims=-1) for t in range(8)], dim=1)
        model._history_positions = None
        canonical = model.input_dynamics(canonical)
        canonical = torch.stack([canonical[:, t].roll(t-1, dims=-1) for t in range(8)], dim=1)
        self.assertTrue(torch.equal(moving, canonical))
        self.assertTrue(torch.equal(moving[:, :2], ordinary[:, :2]))
        self.assertEqual(torch.count_nonzero(ordinary), 0)
        self.assertGreater(torch.count_nonzero(moving), 0)

    def test_identity_gradients_and_restart(self):
        torch.manual_seed(101)
        for discrete in (True, False):
            with self.subTest(discrete=discrete):
                base = Detector(True, discrete, width=16, depth=1, channel_width=2)
                model = TransportDetector(True, discrete, width=16, depth=1, channel_width=2)
                model.load_state_dict(base.state_dict(), strict=True)
                projected = torch.rand(2, 8, 7, 2, 14, 14, requires_grad=True)
                field = torch.arange(CELLS).expand(2, 6, CELLS)
                fixed = base.input_dynamics(projected)
                model._history_positions = field
                same = model.input_dynamics(projected)
                self.assertTrue(torch.equal(same, fixed))
                want = torch.autograd.grad(fixed.sum(), (projected, base.log_tau, base.log_threshold))
                got = torch.autograd.grad(same.sum(), (projected, model.log_tau, model.log_threshold))
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(want, got, strict=True)))
                model._history_positions = torch.roll(field, 1, -1)
                opt = torch.optim.AdamW(model.parameters(), lr=.002)

                def update(network, optim):
                    optim.zero_grad(set_to_none=True)
                    loss = network.input_dynamics(projected).square().mean()
                    loss.backward()
                    self.assertTrue(network.log_tau.grad.isfinite().all())
                    self.assertGreater(network.log_tau.grad.abs().sum(), 0)
                    optim.step()

                update(model, opt)
                with tempfile.TemporaryDirectory() as folder:
                    checkpoint = Path(folder) / "resume.pt"
                    torch.save({"weights": model.state_dict(), "optimizer": opt.state_dict(),
                                "rng": torch.get_rng_state()}, checkpoint)
                    update(model, opt)
                    clone = TransportDetector(True, discrete, width=16, depth=1, channel_width=2)
                    clone_opt = torch.optim.AdamW(clone.parameters(), lr=.002)
                    state = torch.load(checkpoint, weights_only=True)
                    clone.load_state_dict(state["weights"])
                    clone_opt.load_state_dict(state["optimizer"])
                    torch.set_rng_state(state["rng"])
                    clone._history_positions = model._history_positions
                    update(clone, clone_opt)
                    self.assertTrue(all(torch.equal(a, b) for a, b in
                                        zip(model.state_dict().values(), clone.state_dict().values(), strict=True)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
