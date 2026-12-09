import json,re,collections,numpy as np
from pathlib import Path
from scipy.stats import spearmanr
p=Path('runs/snn_h3_20261128'); rows=[json.loads(l) for l in open(p/'responses.jsonl')];good=[x for x in rows if 'response'in x]
by=collections.defaultdict(list)
for x in good:by[(x['generator'],x['video_id'])].append(x)
ranks=[]
for (g,v),xs in by.items():
 for mode in ['default','bf0']:
  z=[x for x in xs if re.fullmatch('x264_crf(23|28|33|38)_'+mode,x['condition'])]
  if len(z)==4:ranks.append({'generator':g,'video_id':v,'mode':mode,'rho':float(spearmanr([int(re.search(r'crf(\d+)',x['condition'])[1]) for x in z],[-x['response'] for x in z]).statistic)})
preds=collections.defaultdict(list)
for l in open('runs/prelim_p3_p7_20261125/predictions.jsonl'):
 x=json.loads(l);preds[(x['generator'],x['video_id'],x['condition'])].append(x['scores']['score'])
assoc=[]
for (g,v),xs in by.items():
 if (g,v,'original') not in preds:continue
 base=np.mean(preds[g,v,'original']);sgn=1 if g in ['real','paired_O'] else -1
 for x in xs:
  k=(g,v,x['condition'])
  if k in preds:assoc.append({'generator':g,'video_id':v,'condition':x['condition'],'response':x['response'],'delta_loss':float(np.logaddexp(0,sgn*np.mean(preds[k]))-np.logaddexp(0,sgn*base))})
s={'n':len(rows),'failures':len(rows)-len(good),'ranks':ranks,'condition_means':{},'association':{},'note':'First-second proxy only; existing CaDet scores are full cached protocol, not aligned new detector replay. No disentanglement claim.'}
for g in sorted(set(x['generator'] for x in good)):
 a=[x for x in assoc if x['generator']==g];s['association'][g]=float(spearmanr([x['response'] for x in a],[x['delta_loss'] for x in a]).statistic)
 for c in sorted(set(x['condition'] for x in good)):
  a=[x['response'] for x in good if x['generator']==g and x['condition']==c];s['condition_means'][g+'|'+c]={'n':len(a),'mean':float(np.mean(a))}
(p/'summary.json').write_text(json.dumps(s,indent=2));(p/'loss_association.json').write_text(json.dumps(assoc,indent=2));print(s['n'],s['failures'])
