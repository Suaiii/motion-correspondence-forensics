"""A causal ON/OFF neuron at each pixel before pooling. No scores or labels needed."""
import torch
from torch.nn import functional as F


def innovations(rgb, cfg):
    if rgb.ndim!=5 or rgb.shape[1:]!=(cfg['n_frames'],3,224,224):
        raise ValueError('eight RGB samples required')
    r,g,b = rgb.unbind(2)
    y = .299*r+.587*g+.114*b
    low = F.avg_pool2d(y,3,stride=1,padding=1,count_include_pad=False)
    return torch.stack(((y+cfg['bias']).log().diff(dim=1)/cfg['threshold'][0],
                        (y-low).diff(dim=1)/cfg['threshold'][1]),2)


def spike(d,arm,cfg):
    cap = cfg['max']
    if arm not in ('D','Z','F','H'):
        raise ValueError('unregistered activation')
    history = arm in ('D','H')
    parts = []
    e = 0.
    for x in d.unbind(1):
        q = x+cfg['leak']*e if history else x
        if arm in ('D','Z'):
            s = q.trunc().clamp(-cap,cap)
        elif arm=='H':
            s = torch.where(q.abs()>=1,q.clamp(-cap,cap),0.)
        else:
            s = q.clamp(-cap,cap)
        if history:
            e = (q-s).clamp(-1,1)
        parts.append(s/cap)
    z = torch.stack(parts,1)
    return torch.cat((z.relu(),(-z).relu()),2)


def products(a):
    out = []
    def add(l,r):
        left,right = l.flatten(3),r.flatten(3)
        z = (left@right.transpose(-1,-2)/left.size(-1)).double().flatten(2)
        out.extend([z.mean(1),z.std(1,unbiased=False)])
    add(a,a)
    add(a[:,:-1],a[:,1:])
    add(a[...,:-1],a[...,1:])
    add(a[...,:-1,:],a[...,1:,:])
    return torch.cat(out,1)


def describe(p,cfg):
    n,t,c,h,w = p.shape
    x = F.avg_pool2d(p.flatten(0,1),cfg['pool']).unflatten(0,(n,t)).double()
    mu = x.mean((-1,-2),keepdim=True)
    sd = x.std((-1,-2),unbiased=False,keepdim=True)
    centered = x-mu
    norm = centered/(sd.square()+cfg['floor']**2).sqrt()
    rate = torch.cat((mu,sd),2).flatten(1)
    features = torch.cat((rate,products(centered),products(norm),products(p)),1)
    if features.shape!=(n,2*t*c+24*c*c):
        raise ValueError('wrong polarity readout')
    return features


def all_features(rgb,cfg):
    d = innovations(rgb,cfg)
    outputs = {}
    for arm in cfg['arms']:
        if arm=='A':
            continue
        p = spike(d,arm,cfg)
        outputs[arm] = describe(p,cfg)
        if arm=='D':
            outputs['A'] = describe(p[:,:,:2]+p[:,:,2:],cfg)
            outputs['activity'] = torch.stack([(p!=0).float().mean((1,3,4)),
                                               (p==1).float().mean((1,3,4)),
                                               p.mean((1,3,4))],1)
    return outputs
