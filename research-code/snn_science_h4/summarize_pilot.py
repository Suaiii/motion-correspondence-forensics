import json,sys,collections,math
from pathlib import Path
out={}
for p in sorted(Path(sys.argv[1]).glob('seed*.jsonl')):
 rows=[json.loads(l) for l in p.open()]; assert all(math.isfinite(r['logit']) for r in rows)
 groups=collections.defaultdict(list)
 for r in rows:
  if r['split']=='development_test':groups[r['condition']].append(r)
 summary={}
 for condition,rs in groups.items():
  real=[r for r in rs if r['label']==0];fake=[r for r in rs if r['label']==1]
  assert len(real)==len(fake)==4
  summary[condition]={'n_real':4,'n_fake':4,'fpr':sum(r['logit']>r['threshold'] for r in real)/4,'recall':sum(r['logit']>r['threshold'] for r in fake)/4,'bce':sum(max(r['logit'],0)-r['label']*r['logit']+math.log1p(math.exp(-abs(r['logit']))) for r in rs)/len(rs)}
 out[p.stem]=summary
print(json.dumps({'results':out,'scope':'Four held-out development ancestors only, FPR resolution .25, not final or 1%FPR evidence. No measured gate; pixel-event head mechanism pilot.'},indent=2))
