import json,re,collections,numpy as np
from types import SimpleNamespace
def spearmanr(a,b):
 a=np.argsort(np.argsort(a));b=np.argsort(np.argsort(b));return SimpleNamespace(statistic=np.corrcoef(a,b)[0,1])
from pathlib import Path
p=Path('runs/snn_h3_20261128');r=[json.loads(l) for l in open(p/'responses.jsonl')];good=[x for x in r if 'response'in x];by=collections.defaultdict(list)
for x in good:by[(x['generator'],x['video_id'])].append(x)
s={'n':len(r),'errors':len(r)-len(good),'ranks':[],'conditional':{}}
for (g,v),xs in by.items():
 for mode in ['default','bf0']:
  z=[x for x in xs if re.fullmatch('x264_crf(23|28|33|38)_'+mode,x['condition'])]
  if len(z)==4:s['ranks'].append([g,v,mode,float(spearmanr([int(re.search(r'crf(\d+)',x['condition'])[1]) for x in z],[-x['response'] for x in z]).statistic)])
for g in sorted(set(x['generator'] for x in good)):
 for c in sorted(set(x['condition'] for x in good)):
  z=[x['response'] for x in good if x['generator']==g and x['condition']==c]
  if z:s['conditional'][g+'|'+c]=[len(z),float(np.mean(z)),float(np.std(z))]
(p/'summary.json').write_text(json.dumps(s,indent=2));print(s['n'],s['errors'])
for g in sorted(set(x[0] for x in s['ranks'])):
 z=[x[3] for x in s['ranks'] if x[0]==g];print(g,len(z),np.mean(z),np.median(z))
pred=collections.defaultdict(list)
for l in open('runs/prelim_p3_p7_20261125/predictions.jsonl'):
 x=json.loads(l);pred[(x['generator'],x['video_id'],x['condition'])].append(x['scores']['score'])
assoc=[]
for (g,v),xs in by.items():
 if (g,v,'original') not in pred:continue
 base=np.mean(pred[g,v,'original']);sign=1 if g in ['real','paired_O'] else -1
 for x in xs:
  k=(g,v,x['condition'])
  if k in pred:assoc.append(dict(generator=g,video_id=v,condition=x['condition'],response=x['response'],delta_loss=float(np.logaddexp(0,sign*np.mean(pred[k]))-np.logaddexp(0,sign*base))))
(p/'loss_association.json').write_text(json.dumps(assoc,indent=2))
