import json,torch
from experts import TemporalExperts

torch.set_num_threads(2)
x=torch.rand(3,8,196,7)
results=[]
for discrete in (True,False):
 for gate in ('uniform','energy','measured'):
  torch.manual_seed(17)
  model=TemporalExperts(channels=7,discrete=discrete,gate=gate)
  signal=torch.ones(3) if gate=='measured' else None
  a=model(x,signal); b=model(x,signal)
  assert torch.equal(a,b)
  a.sum().backward()
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  assert torch.isfinite(a).all()
  results.append(dict(discrete=discrete,gate=gate,parameters=sum(p.numel() for p in model.parameters()),scores=a.detach().tolist(),passed=True))
print(json.dumps(results,indent=2))
