import sys,torch
sys.path.insert(0,'../snn_robust_h2')
from model import Spike
torch.set_num_threads(2)
x=torch.tensor([-1.,0.,.49999,.5,1.49999,1.5,2.49999,2.5,3.49999,3.5,4.,9.],requires_grad=True)
y=Spike.apply(x)
assert y.tolist()==[0.,0.,0.,.25,.25,.5,.5,.75,.75,1.,1.,1.]
assert set(y.tolist())=={0.,.25,.5,.75,1.}
y.sum().backward(); assert torch.isfinite(x.grad).all()
assert x.grad[0]==0 and x.grad[-1]==0
print('H2 boundary and full five-level tests passed; software only')
