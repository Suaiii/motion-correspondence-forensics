"""Synthetic tests only. No media, cache or checkpoint is loaded."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from model import Detector
from transfer_probe import (
    BlockProbe,
    gate_readout_map,
    lif_replay,
    numerical_rank,
    qcu,
    replay,
    spatial_moments,
)


class TransferProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(20261221)

    def assert_bits_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual.flatten().contiguous().view(torch.uint8),
                                    expected.flatten().contiguous().view(torch.uint8)))

    def test_qcu_boundaries_and_collisions(self):
        x = torch.tensor([-1., -.25, 0., .25, .5, 1.49, 1.5, 2.5, 3.5, 4., 5.])
        outputs = qcu(x)
        torch.testing.assert_close(
            outputs["Q"], torch.tensor([0., 0., 0., 0., .25, .25, .5, .75, 1., 1., 1.]),
            atol=0, rtol=0,
        )
        self.assertEqual(outputs["Q"][4].item(), outputs["Q"][5].item())
        self.assertNotEqual(outputs["C"][4].item(), outputs["C"][5].item())
        self.assertEqual(outputs["C"][9].item(), outputs["C"][10].item())
        self.assertNotEqual(outputs["U"][9].item(), outputs["U"][10].item())
        self.assertEqual(outputs["C"][0].item(), 0.)
        self.assertEqual(outputs["U"][0].item(), -.25)
        torch.testing.assert_close(outputs["C"][2:10], outputs["U"][2:10], atol=0, rtol=0)

    def test_lif_output_and_reset_have_distinct_paths(self):
        x = torch.tensor([1.25, .5625]).reshape(1, 2, 1)
        limit = torch.tensor([2.])
        natural = lif_replay(x, limit, limit, natural="Q")
        emitted = lif_replay(x, limit, limit, natural="Q", output="C")
        feedback = lif_replay(x, limit, limit, natural="Q", reset="C", steps=(0,))
        joint = lif_replay(x, limit, limit, natural="Q", output="C", reset="C", steps=(0,))
        for a, b in ((emitted.preactivation, natural.preactivation),
                     (emitted.post_reset, natural.post_reset),
                     (feedback.preactivation, joint.preactivation),
                     (feedback.post_reset, joint.post_reset)):
            self.assert_bits_equal(a, b)
        self.assertEqual(natural.preactivation.flatten().tolist(), [.625, .46875])
        self.assertEqual(natural.output.flatten().tolist(), [.25, 0.])
        self.assertEqual(emitted.output.flatten().tolist(), [.15625, .1171875])
        self.assertEqual(feedback.preactivation.flatten().tolist(), [.625, .515625])
        self.assertEqual(feedback.output.flatten().tolist(), [.25, .25])
        self.assertEqual(joint.output.flatten().tolist(), [.15625, .25])

        unbounded = lif_replay(x, limit, limit, natural="C", output="U")
        continuous = lif_replay(x, limit, limit, natural="C")
        self.assert_bits_equal(unbounded.post_reset, continuous.post_reset)
        with self.assertRaisesRegex(ValueError, "reset modes use Q or C"):
            lif_replay(x, limit, limit, natural="Q", reset="U")
        with self.assertRaisesRegex(ValueError, "outside"):
            lif_replay(x, limit, limit, natural="Q", reset="C", steps=(2,))
        print("LIF Q state t1=0.46875; reset-C state t1=0.515625", flush=True)

    def test_full_b4_shape_identity_and_conv_gn_taps(self):
        x = torch.randn(2, 8, 7, 14, 14)
        for discrete in (True, False):
            with self.subTest(discrete=discrete), torch.inference_mode():
                model = Detector(True, discrete, block_scale=2.).eval()
                model.log_threshold.copy_(torch.linspace(-.6, .6, 7))
                model.log_tau.copy_(torch.linspace(-.9, .9, 7))
                model.channel_norm.weight.copy_(torch.linspace(.7, 1.4, 140))
                model.channel_norm.bias.copy_(torch.linspace(-.2, .4, 140))
                model.fusion[1].running_mean.copy_(torch.linspace(-.2, .2, 256))
                snapshot = {key: tensor.clone() for key, tensor in model.state_dict().items()}
                expected_z, observed = model.temporal_features(x, diagnostics=True)
                expected_logit = model.auxiliary_head(expected_z).squeeze(-1)
                result = replay(model, x)
                self.assert_bits_equal(result.logit, expected_logit)
                self.assert_bits_equal(result.stages["z"], expected_z)
                self.assert_bits_equal(result.stages["gate"].flatten(2), observed["gate"])
                for layer in ("block1", "block4", "block8"):
                    self.assertEqual(result.stages[layer].shape, (2, 8, 256, 14, 14))
                event, conv, gn = (result.stages[key] for key in ("event", "conv", "gn"))
                self.assertEqual(conv.shape, (2, 8, 140, 14, 14))
                scale = F.softplus(model.event_scale)[[0, 0, 0, 1, 2]][None, None, :, None, None]
                self.assert_bits_equal(event[:, 1:, :5], ((x[:, 1:, :5] * scale - .1) / .025).sigmoid())
                self.assertEqual(event[:, 0, :5].count_nonzero(), 0)
                self.assert_bits_equal(event[:, :, 5:], x[:, :, 5:])
                independent_conv = F.conv2d(event.flatten(0, 1), model.channel_conv.weight,
                                            model.channel_conv.bias, padding=1, groups=7)
                independent_gn = F.group_norm(independent_conv, 7, model.channel_norm.weight,
                                              model.channel_norm.bias, model.channel_norm.eps)
                self.assert_bits_equal(conv.flatten(0, 1), independent_conv)
                self.assert_bits_equal(gn.flatten(0, 1), independent_gn)
                self.assertFalse(torch.equal(conv, gn))
                want_output = model.input_dynamics(gn.reshape(2, 8, 7, 20, 14, 14))
                self.assert_bits_equal(result.lif.output, want_output)
                for key, tensor in model.state_dict().items():
                    self.assert_bits_equal(tensor, snapshot[key])
                print(f"identity {'Q' if discrete else 'C'}: "
                      f"Z/O max abs=0; Conv/GN max abs={(conv - gn).abs().max().item():.6g}",
                      flush=True)

    def test_gn_shift_and_spatial_moments_controls(self):
        packet = torch.arange(7 * 4 * 4, dtype=torch.float32).reshape(1, 7, 4, 4) % 13
        grouped_shift = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1, 1)
        shifted = packet + grouped_shift
        norm = torch.nn.GroupNorm(7, 7, affine=False).eval()
        sequence = torch.stack((packet, shifted), dim=1)
        moments = spatial_moments(sequence)
        self.assertEqual(moments.shape, (1, 2, 7, 4))
        torch.testing.assert_close(moments[:, 1, :, 0] - moments[:, 0, :, 0],
                                   grouped_shift.reshape(1, 7), atol=0, rtol=0)
        torch.testing.assert_close(spatial_moments(sequence.flip(1)), moments.flip(1), atol=0, rtol=0)
        difference = (norm(packet) - norm(shifted)).abs().max().item()
        self.assertLess(difference, 2e-6)
        print(f"GN group shift: pre max abs=6; post max abs={difference:.6g}", flush=True)

    def test_final_reset_and_block_site_controls(self):
        model = Detector(True, True, width=24, depth=4, channel_width=2,
                         block_scale=2., block_qkv_scale=1.25, block_output_scale=4.,
                         block_offset=.125).eval()
        # Fixed QKV input straddles a downstream attention bin after switching Q to C.
        with torch.no_grad():
            model.blocks[0].qkv.weight.zero_()
            model.blocks[0].qkv.bias.fill_(.45)
        x = torch.randn(2, 8, 7, 4, 5)
        natural = replay(model, x, block_probe=BlockProbe(1, "qkv"))
        last_reset = replay(model, x, reset="C", steps=(7,))
        self.assert_bits_equal(last_reset.logit, natural.logit)
        self.assert_bits_equal(last_reset.lif.preactivation, natural.lif.preactivation)
        self.assert_bits_equal(last_reset.lif.output, natural.lif.output)
        self.assert_bits_equal(last_reset.lif.post_reset[:, :7], natural.lif.post_reset[:, :7])
        delta_reset = (last_reset.lif.post_reset[:, 7] - natural.lif.post_reset[:, 7]).abs().max().item()
        self.assertGreater(delta_reset, 0.)
        altered = replay(model, x, block_probe=BlockProbe(1, "qkv", "C"))
        self.assertEqual(len(altered.block_preactivations), 3)
        for actual, expected in zip(altered.block_preactivations, natural.block_preactivations):
            self.assert_bits_equal(actual, expected)
            torch.testing.assert_close(actual, torch.full_like(actual, 1.25), atol=0, rtol=0)
        self.assert_bits_equal(altered.lif.output, natural.lif.output)
        self.assert_bits_equal(altered.stages["fusion"], natural.stages["fusion"])
        delta_block = (altered.stages["block1"] - natural.stages["block1"]).abs().max().item()
        self.assertGreater(delta_block, 0.)
        for site in ("attention", "mlp_hidden", "mlp_output"):
            self.assertEqual(len(replay(model, x, block_probe=BlockProbe(1, site)).block_preactivations), 1)
        self.assert_bits_equal(replay(model, x).logit, natural.logit)
        print(f"last reset: post max abs={delta_reset:.6g}; O max abs=0; "
              f"block1 QKV C-vs-Q max abs={delta_block:.6g}", flush=True)

    def test_identity_gate_rejects_drift_and_removes_hooks(self):
        model = Detector(True, True, width=16, depth=1, channel_width=2).eval()
        x = torch.randn(1, 8, 7, 2, 2)
        temporal_features = model.temporal_features

        def changed(x, diagnostics=False):
            temporal, details = temporal_features(x, diagnostics)
            return (temporal + 1 if diagnostics else temporal), details

        with patch.object(model, "temporal_features", changed):
            with self.assertRaisesRegex(RuntimeError, "changed Z"):
                replay(model, x)
        self.assertFalse(model.channel_conv._forward_hooks)
        self.assertNotIn("input_dynamics", model.__dict__)
        self.assertNotIn("read_gate_statistics", model.__dict__)
        replay(model, x)
        with self.assertRaisesRegex(ValueError, "model.eval"):
            replay(model.train(), x)

    def test_gate_affine_rank_and_spatial_collision(self):
        model = Detector(True, True, width=16, depth=1).eval()
        with torch.no_grad():
            model.anomaly_weights.copy_(torch.tensor([.6, -.7, .4]))
            model.anomaly_projection.bias.fill_(.25)
            model.gate_projection.bias.fill_(-.4)
        gate = torch.randn(96, 8, 25).sigmoid()
        stats = torch.stack((gate.mean(-1), gate.amax(-1), gate.std(-1, unbiased=False)), dim=-1)
        with torch.inference_mode():
            a, b = gate_readout_map(model)
            z = model.read_gate_statistics(stats)
            predicted = stats.flatten(1).double() @ a.T + b
            discrepancy = (z - predicted).abs().max().item()
            torch.testing.assert_close(z.double(), predicted, rtol=0, atol=1e-6)
            rank_map = numerical_rank(a)
            rank_z = numerical_rank(z, centered=True)
            self.assertEqual(a.shape, (256, 24))
            self.assertEqual((rank_map, rank_z), (24, 24))
            self.assertEqual(numerical_rank(z, centered=False), 25)
            recovered = (predicted - b) @ torch.linalg.pinv(a.T)
            torch.testing.assert_close(recovered, stats.flatten(1).double(), rtol=0, atol=1e-12)
            degenerate = copy.deepcopy(model)
            degenerate.gate_projection.weight.zero_()
            self.assertEqual(numerical_rank(gate_readout_map(degenerate)[0]), 8)

            grid = torch.tensor([0., .25, .5, 1.]).expand(1, 8, 4)
            permuted = grid.flip(-1)
            self.assertFalse(torch.equal(grid, permuted))

            def summarized(value):
                return torch.stack((value.mean(-1), value.amax(-1),
                                    value.std(-1, unbiased=False)), dim=-1)

            self.assert_bits_equal(summarized(grid), summarized(permuted))
            self.assert_bits_equal(model.read_gate_statistics(summarized(grid)),
                                   model.read_gate_statistics(summarized(permuted)))
        print(f"gate affine: max abs={discrepancy:.6g}; rank(A)={rank_map}; "
              f"centered rank(Z)={rank_z}; raw rank(Z)=25; rank without direct map=8", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
