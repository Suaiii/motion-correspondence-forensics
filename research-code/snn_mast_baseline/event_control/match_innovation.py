"""Signed pulse streams for a seven-grid receiver. No side input at the receiver."""
import torch


def valid(t,like):
    first = torch.tensor([1,1,1,1,2,1,2],device=like.device)
    return (first<=t).view(1,7,1,1)


def transmit(raw,mode):
    if raw.ndim!=5 or tuple(raw.shape[1:])!=(8,7,14,14):
        raise ValueError('Expected B x 8 x 7 x 14 x 14')
    if mode not in ('E','P9','Z9','S9','F','A9'):
        raise ValueError(mode)
    code = raw.new_tensor([-8,-4,-2,-1,0,1,2,4,8])
    bounds = (code[:-1]+code[1:])*.5
    a = raw/(1+raw)
    state = torch.full_like(raw[:,0],8)
    residual = torch.zeros_like(state)
    messages = []
    for t,x in enumerate(a.unbind(1)):
        active = valid(t,state)
        if mode=='A9':
            u = 8*x + .5*residual
            d = (u+.5).floor().clamp(0,8)
            residual = torch.where(active,u-d,0.)
        else:
            if mode=='S9':
                state.fill_(8)
            u = 16*x + (0. if mode in ('F','Z9') else .5)*residual
            if mode=='E':
                d = (u+.5).floor().clamp(0,16)-state
            elif mode=='F':
                d = (u-state).clamp(-8,8)
            else:
                d = code[torch.bucketize(u-state,bounds,right=True)]
            state = torch.where(active,(state+d).clamp(0,16),state)
            error = u-state
            residual = torch.where(active,error if mode=='E' else error.clamp(-.5,.5),0.)
        messages.append(torch.where(active,d,0.))
    return torch.stack(messages,1)


def receive(code,mode):
    """Independent decoder: only the signed messages, masking clock and reset value."""
    if mode=='A9':
        return code/8
    state = torch.full_like(code[:,0],8)
    out = []
    for t,d in enumerate(code.unbind(1)):
        if mode=='S9':
            state.fill_(8)
        state = torch.clamp(state+d,min=0,max=16)
        out.append(torch.where(valid(t,d),state,0.))
    return torch.stack(out,1)/16
