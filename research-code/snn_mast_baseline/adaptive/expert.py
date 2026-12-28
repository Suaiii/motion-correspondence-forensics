"""Thirteen-channel temporal-only expert. The K control changes only requires_grad."""
import torch
from torch import nn
from torch.nn import functional as F

from setup13 import CFG, check, mask
from event_model import fire
from model import Block, Detector


class Expert(nn.Module):
    read_gate_statistics = Detector.read_gate_statistics

    def __init__(self, cell):
        super().__init__()
        arm = CFG['cells'][cell]
        self.discrete = arm['input_discrete']
        self.learn = arm['train_tau_v']
        check(self.discrete == arm['block_discrete'], 'mixed cell')
        cfg = CFG['network']
        self.scale = cfg['block_scale']
        width, self.mult = cfg['width'], cfg['channel_width']
        self.register_buffer('valid', mask())
        self.log_tau = nn.Parameter(torch.zeros(13), requires_grad=self.learn)
        self.log_threshold = nn.Parameter(torch.zeros(13), requires_grad=self.learn)
        self.channel_conv = nn.Conv2d(13, 13*self.mult, 3, padding=1, groups=13)
        self.channel_norm = nn.GroupNorm(13, 13*self.mult)
        self.fusion = nn.Sequential(nn.Conv2d(13*self.mult, width, 1), nn.BatchNorm2d(width))
        self.blocks = nn.ModuleList(Block(width,cfg['heads'],False) for _ in range(cfg['depth']))
        self.gate = nn.Linear(width,1)
        self.readout = 'ema'
        self.anomaly_weights = nn.Parameter(torch.zeros(3))
        self.anomaly_projection = nn.Linear(8,128)
        self.gate_projection = nn.Linear(24,128)
        self.head = nn.Linear(256,1)

    def constants(self):
        return (2*self.log_tau.exp()).clamp(1,20), self.log_threshold.exp().clamp(.05,10)

    def dynamics(self, currents, trace=False):
        # currents[:,0] is frame 1; frame 0 never enters any normalization.
        tau, v = (q[None,:,None,None,None] for q in self.constants())
        leak = 1-tau.reciprocal()
        states, emissions = [], []
        mem = torch.zeros_like(currents[:,0])
        for current,valid in zip(currents.unbind(1), self.valid[1:].unbind(), strict=True):
            active = valid[None,:,None,None,None]
            u = (current + leak*mem) * active
            y = fire(u/v, self.discrete) * active
            mem = (u-y*v) * active
            emissions.append(y)
            if trace:
                states.append(mem)
        out = torch.stack(emissions,1)
        return (out,torch.stack(states,1)) if trace else out

    def encode(self, x):
        b, t, c, h, w = x.shape
        check((t,c,h,w)==(8,13,14,14), 'temporal grids only')
        z = self.channel_norm(self.channel_conv(x[:,1:].flatten(0,1)))
        return self.dynamics(z.reshape(b,7,13,self.mult,h,w))

    def forward(self, x, observe=False):
        levels = self.encode(x)
        mixed = self.fusion(levels.flatten(0,1).flatten(1,2))
        tokens = mixed.flatten(2).transpose(1,2).unflatten(0,(len(x),7))
        rates = []

        def activate(a):
            y = fire(a*self.scale,self.discrete)
            if observe:
                # q, k, v, attention before output projection, hidden MLP, output MLP
                rates.append((y.detach()!=0).float().mean())
            return y

        for block in self.blocks:
            tokens,_ = block(tokens,activate)
        g = self.gate(tokens).squeeze(-1).sigmoid()
        stats = torch.stack((g.mean(-1),g.amax(-1),g.std(-1,correction=0)), -1)
        stats = F.pad(stats,(0,0,1,0))
        score = self.head(self.read_gate_statistics(stats)).squeeze(-1)
        if observe:
            return score, levels, torch.stack(rates).reshape(len(self.blocks),6), g
        return score


def build(seed,cell):
    torch.manual_seed(seed)
    return Expert(cell)
