from pathlib import Path
import json,numpy as np
from sklearn.metrics import roc_auc_score
p=Path('/root/autodl-tmp/cvpr27/runs/p1_wan_native_20261125');rows=[]
for d in sorted(p.glob('G1-*')):
 if (d/'O_scan480.json').exists() and (d/'V_scan480.json').exists():rows.append({'anchor_id':d.name,'O':json.loads((d/'O_scan480.json').read_text()),'V':json.loads((d/'V_scan480.json').read_text())})
r={'n_sources':len(rows),'complete':len(rows)==24,'condition':'cap480 untiled measurement; tiled bf16-normalize-first V generation','metrics':{}};rng=np.random.default_rng(20261125)
for k in ['Ppk','C4','C8']:
 a=np.array([x['O'][k] for x in rows]);b=np.array([x['V'][k] for x in rows]);n=len(a);bs=[];da=[]
 for _ in range(2000):
  ix=rng.integers(n,size=n);bs.append(roc_auc_score([0]*n+[1]*n,np.r_[a[ix],b[ix]]));da.append((b[ix]-a[ix]).mean())
 r['metrics'][k]={'AUROC':roc_auc_score([0]*n+[1]*n,np.r_[a,b]),'AUROC_source_bootstrap95':np.quantile(bs,[.025,.975]).tolist(),'paired_mean_delta':float((b-a).mean()),'paired_delta_bootstrap95':np.quantile(da,[.025,.975]).tolist(),'V_greater_count':int((b>a).sum())}
(p/'SCAN480_SUMMARY.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
