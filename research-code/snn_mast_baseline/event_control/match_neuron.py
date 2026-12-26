"""Differentiable threshold, error feedback and prediction on the seven retained grids."""
import math
import torch
from torch import nn


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u):
        ctx.save_for_backward((u>=0)&(u<=16))
        return (u+.5).floor().clamp(0,16)

    @staticmethod
    def backward(ctx,d):
        gate, = ctx.saved_tensors
        return d*gate


def moments(x,y):
    a,b = x.flatten(3),y.flatten(3)
    p = (a@b.transpose(-1,-2)/a.size(-1)).flatten(2)
    return torch.cat((p.mean(1),p.std(1,unbiased=False)),1)


def describe(s,decay):
    mu = s.mean((-1,-2),keepdim=True)
    sd = s.std((-1,-2),unbiased=False,keepdim=True)
    features = [torch.cat((mu,sd),2).flatten(1)]
    lagged = []
    h = s-mu
    for x in (h,h/(sd.square()+.02**2).sqrt()):
        a = x[:,2:]
        features += [moments(a,a),moments(a[:,:-1],a[:,1:]),
                     moments(a[...,:-1,:],a[...,1:,:]),moments(a[...,:-1],a[...,1:])]
        prev = []
        value,weight = 0.,0.
        for t in a[:,:-1].unbind(1):
            value = t+decay*value
            weight = 1+decay*weight
            prev.append(value/weight)
        history = torch.stack(prev,1)
        current = a[:,1:]-history
        lagged.extend([moments(current,current),moments(current,history)])
    return torch.cat([*features,*lagged],1)


class Neurons(nn.Module):
    def __init__(self,arm,model):
        super().__init__()
        if arm not in ('D','Z','K','F'):
            raise ValueError(arm)
        self.arm = arm
        m,s,beta = [torch.tensor(t,dtype=torch.double) for t in model]
        self.register_buffer('mean',m)
        self.register_buffer('scale',s)
        self.params = nn.Parameter(torch.zeros(3,7,dtype=m.dtype),requires_grad=(arm!='K'))
        self.beta = nn.Parameter(beta)

    def factors(self):
        gain,leak,history = self.params.unbind(0)
        return torch.stack(((math.log(2)*gain.tanh()).exp(),.05+.9*leak.sigmoid(),.05+.9*history.sigmoid()))

    def encode(self,raw):
        gain,leak,history = self.factors().view(3,7,1,1).unbind(0)
        input_value = 16*raw/(raw+gain)
        e,steps = 0.,[]
        for a in input_value.unbind(1):
            u = a+leak*e if self.arm in ('D','K') else a
            n = u.clamp(0,16) if self.arm=='F' else Spike.apply(u)
            e = u-n
            steps.append(n/16)
        return torch.stack(steps,1),history

    def forward(self,raw,trace=False):
        spikes,history = self.encode(raw)
        x = describe(spikes,history)
        z = ((x-self.mean)/self.scale)@self.beta[:-1]+self.beta[-1]
        return (z,x,spikes) if trace else z
