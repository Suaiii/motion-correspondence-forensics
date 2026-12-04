"""Independent per-file threshold and source audit. Input glob arguments."""
import sys,glob,json,pathlib,math,hashlib
results=[]
for pat in sys.argv[1:]:
 for fn in sorted(glob.glob(pat)):
  rows=[json.loads(l) for l in open(fn)]; assert rows
  score=lambda r:r['logit']
  assert all(math.isfinite(score(r)) for r in rows)
  sets={s:{r['ancestor_id'] for r in rows if r['split']==s} for s in {r['split'] for r in rows}}
  names=list(sets)
  assert all(not sets[names[i]]&sets[names[j]] for i in range(len(names)) for j in range(i))
  cal=[r for r in rows if r['split'] in ('cal','calibration') and r['label']==0 and r['condition']=='original'];assert len(cal)==4
  threshold=max(map(score,cal));assert all(r['threshold']==threshold for r in rows)
  assert all(int(r['prediction'])==int(score(r)>threshold) for r in rows)
  ev=[r for r in rows if r['split'] in ('eval','development_test')]; assert len({r['ancestor_id'] for r in ev})==4
  metrics={}
  for c in sorted({r['condition'] for r in ev}):
   real=[r for r in ev if r['condition']==c and r['label']==0];fake=[r for r in ev if r['condition']==c and r['label']==1];assert len(real)==len(fake)==4
   metrics[c]={'fpr':sum(score(r)>threshold for r in real)/4,'recall':sum(score(r)>threshold for r in fake)/4,'real_n':4,'fake_n':4}
  results.append({'file':fn,'sha256':hashlib.sha256(pathlib.Path(fn).read_bytes()).hexdigest(),'threshold':threshold,'ancestor_counts':{s:len(v) for s,v in sets.items()},'conditions':metrics})
print(json.dumps(results,indent=2))
