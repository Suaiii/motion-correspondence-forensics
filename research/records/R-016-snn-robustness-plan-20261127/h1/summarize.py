import json,numpy as np,csv
from pathlib import Path
O=Path(__file__).resolve().parent;rs=[json.loads(l) for l in open(O/'samples.jsonl')];base={(r['generator'],r['video_id']):r for r in rs if r['condition']=='original'};pairs=[]
for r in rs:
 b=base.get((r['generator'],r['video_id']))
 if b is None:continue
 for stage in r['stats']:
  for c in range(5):
   for metric in ['mean','hoyer','above_half']:
    x=r['stats'][stage][c][metric];y=b['stats'][stage][c][metric];pairs.append(dict(generator=r['generator'],source=r.get('split_group_id'),video=r['video_id'],condition=r['condition'],stage=stage,channel=['HF','Sobel','Chroma','AbsDiff','Diff2'][c],metric=metric,clean=y,value=x,delta=x-y,relative=None if y==0 else (x-y)/y))
with open(O/'paired.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)
groups={}
for p in pairs:groups.setdefault(tuple(p[k] for k in ['generator','condition','stage','channel','metric']),[]).append(p)
rng=np.random.default_rng(20261128);summary=[]
for key,ps in groups.items():
 ds=np.array([p['delta'] for p in ps]);bs=np.array([p['clean'] for p in ps]);sd=bs.std(ddof=1);boot=ds[rng.integers(0,len(ds),(2000,len(ds)))].mean(1)
 summary.append(dict(zip(['generator','condition','stage','channel','metric'],key))|dict(n=len(ds),delta=float(ds.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),clean_sd=float(sd),standardized=None if sd==0 else float(ds.mean()/sd),relative_mean=float(np.mean([p['relative'] for p in ps if p['relative'] is not None])) if any(p['relative'] is not None for p in ps) else None))
(O/'summary.json').write_text(json.dumps(dict(n=len(rs),max_pts_error=max(r['max_error'] for r in rs),duplicates=sum(r['duplicates'] for r in rs),summary=summary),indent=2))
print(len(rs),len(pairs),len(summary))
