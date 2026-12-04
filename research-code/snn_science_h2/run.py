import os,json,time,hashlib,sys
os.environ['OMP_NUM_THREADS']='2'
import torch
from pathlib import Path
from model import Model
torch.set_num_threads(2)
epochs=int(sys.argv[2]);p=Path(sys.argv[3]);p.mkdir(parents=True,exist_ok=False)
d=torch.load(sys.argv[1],weights_only=False);x=d['x'].float();rows=d['rows'];ids=sorted(set(r['ancestor_id'] for r in rows),key=lambda a:hashlib.sha256(a.encode()).hexdigest());spl={a:('train' if i<16 else 'cal' if i<20 else 'eval') for i,a in enumerate(ids)}
assert len(ids)==24 and all(ids)
keys=[(r['ancestor_id'],r['label'],r['condition']) for r in rows];assert len(keys)==len(set(keys))
assert len(rows)==24*2*15
(p/'split.json').write_text(json.dumps(dict(seed=int(sys.argv[4]) if len(sys.argv)>4 else 17,lr=1e-4,updates_per_arm=8*epochs,split=spl,cache_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),epochs=epochs,order='manifest-fixed'),indent=2))
y=torch.tensor([r['label'] for r in rows]).float();ix=[i for i,r in enumerate(rows) if spl[r['ancestor_id']]=='train' and r['condition']=='original'];assert len(ix)==32 and x.shape==(720,8,196,5) and torch.isfinite(x).all()
conditions=set(r['condition'] for r in rows);assert len(conditions)==15
assert set(keys)=={(a,l,c) for a in ids for l in [0,1] for c in conditions}
device='cuda';report=[]
for integ in [False,True]:
 for disc in [False,True]:
  torch.manual_seed(int(sys.argv[4]) if len(sys.argv)>4 else 17);m=Model(integ,disc).to(device);opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.01);torch.cuda.reset_peak_memory_stats();start=time.time()
  for ep in range(epochs):
   m.train()
   for k in range(0,len(ix),4):
    j=ix[k:k+4];opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x[j].to(device)),y[j].to(device));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
   print(integ,disc,ep,float(loss),flush=True)
  torch.cuda.synchronize();elapsed=time.time()-start;m.eval();scores=[]
  with torch.no_grad():
   for k in range(0,len(x),4):scores.extend(m(x[k:k+4].to(device)).cpu().tolist())
  assert all(torch.isfinite(torch.tensor(scores)))
  assert sum(spl[r['ancestor_id']]=='cal' and r['label']==0 and r['condition']=='original' for r in rows)==4
  th=max(scores[i] for i,r in enumerate(rows) if spl[r['ancestor_id']]=='cal' and r['label']==0 and r['condition']=='original');name=f'i{int(integ)}d{int(disc)}'
  with open(p/(name+'.jsonl'),'w') as f:
   for r,z in zip(rows,scores):f.write(json.dumps({**r,'split':spl[r['ancestor_id']],'logit':z,'threshold':th,'prediction':int(z>th)})+'\n')
  torch.save(m.state_dict(),p/(name+'.pt'));report.append(dict(arm=name,parameters=sum(a.numel() for a in m.parameters()),seconds=elapsed,epoch_seconds=elapsed/epochs,peak_bytes=torch.cuda.max_memory_allocated(),last_loss=float(loss)));(p/'profile.json').write_text(json.dumps(report,indent=2))
