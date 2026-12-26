"""The temporal-only MAST path. Legacy behavior is reachable only from unit tests."""
import sys
import torch
from torch.nn import functional as F
from common import CFG, HERE, check

sys.path.insert(0, str(HERE.parent))
from model import Detector, Multispike, RectangularMultispike


class RectangularContinuous(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q):
        ctx.save_for_backward(q)
        return q.clamp(0, 4) / 4

    @staticmethod
    def backward(ctx, dy):
        q, = ctx.saved_tensors
        return dy * ((q > 0) & (q < 4)) / 4


def fire(q, discrete):
    return (RectangularMultispike if discrete else RectangularContinuous).apply(q)


def history(z):
    """First supplied time is valid. State is spatial, channel-local and clip-local."""
    initial, *tail = z.unbind(1)
    b = initial
    out = [initial]
    for current in tail:
        out.append(current + current * (1 - current) * (current - b))
        b = (b + current) * 0.5
    return torch.stack(out, 1)


def encode(x, mapping):
    # x is nonnegative and already scaled. Structural padding never seeds history.
    zero = torch.zeros_like(x[:, :1])
    if mapping == 'O':
        return torch.cat((zero, torch.sigmoid((x[:, 1:] - 0.1) / 0.025)), 1)
    check(mapping in ('S', 'T'), 'mapping')
    m = x.new_tensor(-4.).sigmoid()
    z = m + (1 - m) * (x / (1 + x))
    first, second = z[:, 1:, :4], z[:, 2:, 4:5]
    if mapping == 'T':
        first, second = history(first), history(second)
    diff2 = torch.cat((m.expand_as(x[:, 1:2, 4:5]), second), 1)
    return torch.cat((zero, torch.cat((first, diff2), 2)), 1)


class EventDetector(Detector):
    def __init__(self, mapping, input_discrete, block_discrete, reset_mode, *, legacy=False, **network):
        # Keep state_dict and initialization order compatible with the shared reference.
        super().__init__(integrate=True, discrete=input_discrete,
                         block_surrogate='atan' if legacy else 'rectangular', **network)
        check(mapping in ('O','S','T') and reset_mode in ('output','none','continuous','discrete'), 'mode')
        check(not legacy or (mapping=='O' and input_discrete==block_discrete and reset_mode=='output'), 'legacy')
        self.mapping = mapping
        self.input_discrete = input_discrete
        self.block_discrete = block_discrete
        self.reset_mode = reset_mode
        self.legacy = legacy
        self.classifier.requires_grad_(False)

    def activate(self, q):
        if self.legacy:
            return Multispike.apply(q) if self.input_discrete else q.clamp(0,4)/4
        return fire(q, self.input_discrete)

    def activate_block(self, value):
        scaled = value * self.block_scale
        if self.legacy:
            return self.activate(scaled)
        return fire(scaled, self.block_discrete)

    def input_dynamics(self, projected, trace=False):
        theta = self.log_threshold.exp().clamp(.05, 10)[None,:,None,None,None]
        tau = (2*self.log_tau.exp()).clamp(1, 20)[None,:,None,None,None]
        leak = 1 - tau.reciprocal()
        state = torch.zeros_like(projected[:,0])
        levels, states = [], []
        for current in projected.unbind(1):
            u = current + leak * state
            q = u / theta
            s = self.activate(q)
            if self.reset_mode == 'output':
                state = u - s * theta
            elif self.reset_mode == 'none':
                state = u
            else:  # synthetic controls only
                state = u - fire(q, self.reset_mode=='discrete') * theta
            levels.append(s)
            if trace:
                states.append(state)
        outputs = torch.stack(levels, 1)
        return (outputs, torch.stack(states, 1)) if trace else outputs

    def grid(self, residual, mapping=None):
        scales = F.softplus(self.event_scale)[[0,0,0,1,2]]
        pixels = encode(residual[:,:,:5] * scales[None,None,:,None,None], mapping or self.mapping)
        return torch.cat((pixels, residual[:,:,5:]), 2)

    def temporal_features(self, residual, diagnostics=False, *, mapping=None):
        b,t,_,h,w = residual.shape
        grid = self.grid(residual, mapping)
        conv = self.channel_conv(grid.flatten(0,1))
        projected = self.channel_norm(conv).reshape(b,t,7,self.channel_width,h,w)
        activity = self.input_dynamics(projected)
        mixed = self.fusion(activity.flatten(0,1).flatten(1,2))
        tokens = mixed.flatten(2).transpose(1,2).unflatten(0,(b,t))
        for block in self.blocks:
            tokens, _ = block(tokens, self.activate_block)
        gate = self.gate(tokens).squeeze(-1).sigmoid()
        statistics = torch.stack((gate.mean(-1), gate.amax(-1), gate.std(-1,unbiased=False)), -1)
        obs = {}
        if diagnostics:
            obs = dict(write=grid[:,:,:5], conv=conv.reshape_as(projected), norm=projected,
                       levels=activity, gate=gate)
        return self.read_gate_statistics(statistics), obs

    def forward(self, residual, diagnostics=False, *, mapping=None):
        z, obs = self.temporal_features(residual, diagnostics, mapping=mapping)
        score = self.auxiliary_head(z).squeeze(-1)
        return (score, obs) if diagnostics else score


def build(seed, cell, cfg=CFG):
    check(cell in cfg['main'] + cfg['reference'], 'unregistered cell')
    torch.manual_seed(seed)
    return EventDetector(cell[0], **cfg['arms'][cell[1]], **cfg['network'])
