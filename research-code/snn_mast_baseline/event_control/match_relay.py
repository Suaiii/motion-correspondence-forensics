"""A trainable synaptic readout of ordered event coincidences, with matched controls."""
import hashlib
import torch
from torch import nn


def describe(s):
    z = s.flatten(3)
    center = z.mean(3,keepdim=True)
    sd = z.std(3,keepdim=True,unbiased=False)
    rates = torch.cat((center,sd),dim=2).squeeze(3)
    seq = [rates[:,2:],rates[:,1:-1]]
    check = [rates.flatten(1)]
    for arr in (z-center,(z-center)/(sd.square()+.02**2).sqrt()):
        a = arr[:,2:].unflatten(-1,(14,14))
        for left,right in [(a,a),(a[:,:-1],a[:,1:]),(a[...,:-1,:],a[...,1:,:]),(a[...,:-1],a[...,1:])]:
            l,r = left.flatten(3),right.flatten(3)
            product = (l@r.transpose(-1,-2)/l.shape[-1]).flatten(2)
            check.extend((product.mean(1),product.std(1,unbiased=False)))
            if product.size(1)==5:
                product = torch.cat((torch.zeros_like(product[:,:1]),product),1)
            seq.append(product)
    return torch.cat(seq,-1),torch.cat(check,1)


def normalize(x,mean,sd):
    v = (x-mean)/sd
    for start in (28+49,28+5*49):
        v[:,0,start:start+49] = 0.
    return v.float()


def order(ids,prefix):
    def positions(s):
        return sorted(range(6),key=lambda j:hashlib.sha256((prefix+s+':'+str(j)).encode()).digest())
    return torch.tensor([positions(i) for i in ids])


class Fire(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,hard):
        ctx.save_for_backward(x)
        q = (x+.5).floor() if hard else x
        return q.clamp(0,4)/4

    @staticmethod
    def backward(ctx,grad):
        x, = ctx.saved_tensors
        return grad*((x>0)&(x<4))/4,None


class Relay(nn.Module):
    def __init__(self,mode,cfg):
        super().__init__()
        dim = cfg['train']['hidden']
        self.synapse = nn.Linear(cfg['features'],dim)
        self.synapse.bias.data.fill_(cfg['train']['bias'])
        self.rho = nn.Parameter(torch.zeros(dim))
        self.head = nn.Linear(3*dim,1)
        self.hard = mode!='F'
        self.carry = mode!='Z'

    def forward(self,x,trace=False):
        q = self.synapse(x)
        leak = self.rho.sigmoid()*float(self.carry)
        state = 0.
        spikes = []
        for step in q.unbind(1):
            u = step+leak*state
            s = Fire.apply(u,self.hard)
            state = u-4*s
            spikes.append(s)
        z = torch.stack(spikes,1)
        y = torch.cat((z.mean(1),(z.var(1,unbiased=False)+1e-4).sqrt(),z[:,-1]),1)
        logits = self.head(y).squeeze(1)
        return (logits,z) if trace else logits
