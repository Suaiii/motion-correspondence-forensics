"""Out-of-factorial dense reference and readout-only counterfactuals."""
from pathlib import Path
import sys

import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'event_a'))
from common import CFG, check
from event_model import Detector


class Dense(Detector):
    def __init__(self, seed, network=None):
        torch.manual_seed(seed)
        super().__init__(False, False, dense_reference=True, **(network or CFG['network']))
        self.classifier.requires_grad_(False)
        self.log_threshold.requires_grad_(False)
        self.log_tau.requires_grad_(False)

    def forward(self, residual, diagnostics=False):
        features, obs = self.temporal_features(residual, diagnostics=diagnostics)
        score = self.auxiliary_head(features).squeeze(-1)
        if not diagnostics:
            return score
        # A's diagnostics expect time on axis 1; input_rate has channels instead.
        return score, {'gate': obs['gate'], 'layer_rms': obs['layer_rms'],
                       'layer_activity': obs['layer_activity']}


def masks(device):
    axis = 2 * torch.arange(14, device=device) - 13
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    return {'empty': slice(None), 'edge': (torch.maximum(y.abs(), x.abs()) < 13).flatten(),
            'center': (y.square() + x.square() > 58).flatten()}


def mask_scores(net, gate):
    check(gate.shape[1:] == (8, 196), 'not the original gate grid')
    scores = []
    for name, keep in masks(gate.device).items():
        values = gate[..., keep]
        check(values.shape[-1] == (196 if name == 'empty' else 144), 'bad mask')
        stats = torch.stack((values.mean(-1), values.amax(-1), values.std(-1, unbiased=False)), -1)
        scores.append(net.auxiliary_head(net.read_gate_statistics(stats)).squeeze(-1))
    return torch.stack(scores, dim=1)
