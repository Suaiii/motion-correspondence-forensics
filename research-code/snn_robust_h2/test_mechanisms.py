import json, torch
from model import Arm, Spike
torch.set_num_threads(2)
torch.manual_seed(2027)
checks={}
def check(k,v):
    checks[k]=bool(v)
    assert checks[k],k
u=torch.tensor([-.5,0,.49,.5,1.5,3.5,5.],requires_grad=True)
s=Spike.apply(u)
check('hard_five_levels',set(s.tolist())=={0.,.25,.5,1.})
s.sum().backward(); check('surrogate_finite_nonzero',torch.isfinite(u.grad).all() and u.grad[3]>0 and u.grad[0]==0 and u.grad[-1]==0)
x=torch.rand(2,8,4,5)
base=Arm(False,False); counts=[]
for i in (False,True):
 for d in (False,True):
    m=Arm(i,d); m.load_state_dict(base.state_dict()); counts.append(sum(p.numel() for p in m.parameters()))
    a=m(x); m(torch.rand_like(x)); check(f'reset_{i}_{d}',torch.equal(a,m(x)))
    check(f'batch_isolation_{i}_{d}',torch.allclose(a,torch.cat([m(x[j:j+1]) for j in range(2)]),atol=1e-6))
    a.sum().backward(); check(f'gradient_{i}_{d}',all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()) and m.proj.weight.grad.abs().sum()>0)
check('equal_parameters',len(set(counts))==1)
# Controlled impulse proves integration has memory; stateless encoding has none.
pulse=torch.zeros(1,4,1,5); pulse[:,0]=3
for d in (False,True):
 m=Arm(True,d)
 with torch.no_grad(): m.proj.weight.fill_(.2); m.proj.bias.zero_()
 n=Arm(False,d); n.load_state_dict(m.state_dict())
 check(f'impulse_memory_{d}',m.encode(pulse)[:,1].abs().sum()>0 and n.encode(pulse)[:,1].abs().sum()==0)
 check(f'order_positive_{d}',not torch.equal(m.encode(pulse.flip(1)).flip(1),m.encode(pulse)))
print(json.dumps({'status':'software_checks_only','checks':checks,'parameters_per_arm':counts},indent=2))
