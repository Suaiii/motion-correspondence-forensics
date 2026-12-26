"""Per-channel event matching on the same seven grids; no semantic bypass."""
import torch
import swap
from common import CFG, check
from event_model import EventDetector


class MatchedDetector(EventDetector):
    def __init__(self, mode, arm, cfg):
        super().__init__('S', **CFG['arms'][arm], **CFG['network'])
        check(mode in 'NQ' and arm in 'DF', 'unknown endpoint')
        self.mode = mode
        self.anchor = cfg['anchor']
        self.charge = cfg['reset']

    def grid(self, residual, mapping=None):
        structure = residual[:, :, :3]
        denom = structure.mean((-1, -2), keepdim=True) + self.anchor
        return super().grid(torch.cat((structure / denom, residual[:, :, 3:]), 2), mapping)

    def input_dynamics(self, projected, trace=False):
        if self.mode == 'N':
            return super().input_dynamics(projected, trace)
        theta = self.log_threshold.exp().clamp(.05, 10)[None,:,None,None,None]
        tau = (2*self.log_tau.exp()).clamp(1, 20)[None,:,None,None,None]
        leak = 1 - tau.reciprocal()
        state = torch.zeros_like(projected[:, 0])
        levels, states = [], []
        for current in projected.unbind(1):
            u = current + leak * state
            s = self.activate(u / theta)
            state = u - self.charge * s * theta
            levels.append(s)
            if trace:
                states.append(state)
        z = torch.stack(levels, 1)
        return (z, torch.stack(states, 1)) if trace else z


def build(seed, cell, cfg):
    check(cell in cfg['cells'], 'unregistered arm')
    torch.manual_seed(seed)
    return MatchedDetector(*cell, cfg)
