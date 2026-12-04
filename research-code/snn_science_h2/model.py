"""Matched full-depth pixel mechanism model, not MAST reproduction."""
import torch
from torch import nn
class Quant(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x):
  ctx.save_for_backward(x);return x.clamp(0,4).round()/4
 @staticmethod
 def backward(ctx,g):
  x,=ctx.saved_tensors;return g*((x>0)&(x<4))/4
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.norm=nn.LayerNorm(256);self.qkv=nn.Linear(256,768);self.out=nn.Linear(256,256);self.mlp=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,640),nn.GELU(),nn.Linear(640,256))
 def forward(self,x,act):
  q,k,v=self.qkv(self.norm(x)).chunk(3,-1);q,k,v=[act(a).reshape(*a.shape[:-1],4,64).transpose(-2,-3) for a in (q,k,v)]
  y=(q@(k.transpose(-1,-2)@v))/x.shape[-2];y=y.transpose(-2,-3).flatten(-2)
  x=x+self.out(y);return x+self.mlp(x)
class Model(nn.Module):
 def __init__(self,integrate,discrete):
  super().__init__();self.integrate=integrate;self.discrete=discrete;self.proj=nn.Linear(5,256);self.blocks=nn.ModuleList([Block() for _ in range(8)]);self.head=nn.Linear(256,1)
 def act(self,x):return Quant.apply(x) if self.discrete else x.clamp(0,4)/4
 def forward(self,x):
  x=self.proj(x);s=torch.zeros_like(x[:,0]);zs=[]
  for t in range(x.shape[1]):
   u=x[:,t]+(.5*s if self.integrate else 0);a=self.act(u);s=u-a;zs.append(a)
  x=torch.stack(zs,1)
  for b in self.blocks:x=b(x,self.act)
  z=x.mean(2);s=torch.zeros_like(z[:,0])
  for t in range(z.shape[1]):s=.5*s+.5*z[:,t]
  return self.head(s).squeeze(-1)
