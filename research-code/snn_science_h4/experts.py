"""Matched temporal expert mechanism, not full MAST."""
import torch
from torch import nn

class Quantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(0,4).round()/4
    @staticmethod
    def backward(ctx, grad):
        x,=ctx.saved_tensors
        return grad*((x>0)&(x<4))/4

class TemporalExperts(nn.Module):
    def __init__(self, channels=5, width=16, discrete=True, gate='uniform'):
        super().__init__()
        if gate not in ('uniform','measured','energy'): raise ValueError(gate)
        self.proj=nn.Linear(channels,width)
        self.head=nn.Linear(width,1)
        self.gate=gate
        self.discrete=discrete
        self.taus=(0.,.5,.9)
        self.gater=nn.Linear(1,3) if gate!='uniform' else None
    def forward(self,x,signal=None):
        # x B,T,N,C. All state is reset per forward/clip.
        p=self.proj(x)
        features=[]
        for tau in self.taus:
            state=torch.zeros_like(p[:,0]); seq=[]
            for t in range(p.shape[1]):
                u=tau*state+p[:,t]
                a=Quantize.apply(u) if self.discrete else u.clamp(0,4)/4
                state=u-a
                seq.append(a)
            features.append(torch.stack(seq,1).mean((1,2)))
        z=torch.stack(features,1)
        if self.gate=='uniform': weights=z.new_full((len(x),3),1/3)
        else:
            if self.gate=='energy': signal=(x[:,1:]-x[:,:-1]).square().mean((1,2,3))
            if signal is None or signal.shape != (len(x),): raise ValueError('one measured signal per clip required')
            if not torch.isfinite(signal).all(): raise ValueError('missing/nonfinite signal')
            weights=self.gater(signal[:,None]).softmax(-1)
        return self.head((z*weights[:,:,None]).sum(1)).squeeze(-1)

def paired_objective(model, clean, degraded, labels, consistency=False):
    a=model(clean); b=model(degraded)
    loss=(nn.functional.binary_cross_entropy_with_logits(a,labels)+nn.functional.binary_cross_entropy_with_logits(b,labels))/2
    if consistency: loss=loss+(a.sigmoid()-b.sigmoid()).square().mean()
    return loss
