"""Matched 2x2 research scaffold, not a MAST reproduction or trained detector."""
import torch
from torch import nn

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return torch.floor(u.clamp(0,4)+.5)/4
    @staticmethod
    def backward(ctx, grad):
        u, = ctx.saved_tensors
        slope=sum(1/(1+(torch.pi*(u-k-.5))**2) for k in range(4))
        return grad*slope*((u>0)&(u<4))/4

class Arm(nn.Module):
    def __init__(self, integrate, discrete, channels=5, width=16):
        super().__init__()
        self.integrate, self.discrete = integrate, discrete
        self.proj=nn.Linear(channels,width)
        # Fixed tau/threshold avoid inactive parameters in stateless arms.
        self.qkv=nn.Linear(width,3*width)
        self.out=nn.Linear(width,width)
        self.head=nn.Linear(width,1)
    def activation(self,u):
        return Spike.apply(u) if self.discrete else u.clamp(0,4)/4
    def encode(self,x):
        # B,T,N,C; state exists only within this call, never across clips/batches.
        p=self.proj(x); v=torch.zeros_like(p[:,0]); seq=[]
        for t in range(p.shape[1]):
            u=.5*v+p[:,t] if self.integrate else p[:,t]
            a=self.activation(u); seq.append(a)
            # Matched soft-reset operation in BOTH integrated arms isolates discreteness.
            v=u-a
        return torch.stack(seq,1)
    def forward(self,x):
        z=self.encode(x)
        q,k,v=self.qkv(z).chunk(3,-1)
        # Identical frame-local linear attention, no temporal attention mixing.
        y=self.out((q@k.transpose(-1,-2))@v/z.shape[-2])
        # Common terminal EMA is held fixed in all four arms.
        s=y.mean(2); a=torch.zeros_like(s[:,0])
        for t in range(s.shape[1]): a=.5*a+.5*s[:,t]
        return self.head(a).squeeze(-1)
