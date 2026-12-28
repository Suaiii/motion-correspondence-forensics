"""Oracle checks: scalar recurrence and analytic derivative through a reset, padding immunity."""
import math
import torch
from setup13 import CELLS, check, mask
from engine import model_hash
from expert import build, fire
from build_inputs import assemble


def verify():
    torch.set_num_threads(2)
    hashes = set()
    x = torch.rand(2,8,7,14,14)
    x[:,~mask()[:,:7]]=0
    d = torch.randn(2,5,3,14,14)
    grid = assemble(x,d)
    check(torch.equal(grid[:,:,:7],x/(1+x)), 'base channels')
    check(torch.equal((grid[:,3:,7:10]>0), d>0) and torch.equal(grid[:,3:,10:]>0,d<0), 'sign')
    alt = grid.clone()
    alt[:,~mask()] = 123.
    for cell in CELLS:
        net = build(17,cell).eval()
        hashes.add(model_hash(net))
        q = torch.tensor([-1.,0.,.49,.5,1.5,2.5,3.5,4.,4.2],requires_grad=True)
        a = fire(q,net.discrete)
        target = torch.tensor([0,0,0,1,2,3,4,4,4])/4 if net.discrete else q.clip(0,4)/4
        check(torch.equal(a,target),'levels')
        a.sum().backward()
        check(torch.equal(q.grad,torch.tensor([0,0,1,1,1,1,1,0,0])/4),'open support')
        steps = [.75,.625,-.5,1.5,3.,4.,-.75]
        current = torch.tensor(steps)[None,:,None,None,None,None].expand(1,7,13,1,1,1).clone().requires_grad_()
        levels,states = net.dynamics(current,True)
        for c in range(13):
            mem = 0.
            for i,s in enumerate(steps):
                u = s+.5*mem if mask()[i+1,c] else 0.
                y = min(4,max(0,math.floor(u+.5) if net.discrete else u))/4
                mem = u-y
                check(float(levels[0,i,c].detach())==y and float(states[0,i,c].detach())==mem, 'reset')
        levels[0,1,0].sum().backward()
        check(current.grad[0,0,0].item()==.25*.5*.75 and current.grad[0,1,0].item()==.25, 'BPTT')
        with torch.no_grad():
            out = net(grid,True)
            other = net(alt,True)
            check(all(torch.equal(a,b) for a,b in zip(out,other,strict=True)) and
                  not out[1][:,~mask()[1:]].count_nonzero(), 'padding')
    check(len(hashes)==1,'initialization')
    return dict(verified=True,initial=hashes.pop(),cells=list(CELLS))


if __name__=='__main__':
    print(verify())
