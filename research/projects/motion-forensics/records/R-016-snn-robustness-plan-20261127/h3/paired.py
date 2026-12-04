exec(open('runs/snn_h3_20261128/analyze.py').read())
def rank(a):
 a=np.array(a);return np.array([sum(a<v)+(sum(a==v)-1)/2 for v in a])
def corr(a,b):return float(np.corrcoef(rank(a),rank(b))[0,1])
rng=np.random.default_rng(20261128);res={}
for c in sorted(set(x['condition'] for x in good)):
 o={x['video_id']:x['response'] for x in good if x['generator']=='paired_O' and x['condition']==c};v={x['video_id']:x['response'] for x in good if x['generator']=='paired_V' and x['condition']==c};d=np.array([v[k]-o[k] for k in sorted(o.keys()&v.keys())])
 if len(d):res[c]={'n':len(d),'V_minus_O':float(d.mean()),'ci':np.quantile([rng.choice(d,len(d)).mean() for _ in range(2000)],[.025,.975]).tolist()}
for g in sorted(set(x['generator'] for x in assoc)):
 z=[x for x in assoc if x['generator']==g and x['condition']!='original'];ids=sorted(set(x['video_id'] for x in z));boot=[]
 for _ in range(500):
  b=[x for k in rng.choice(ids,len(ids)) for x in z if x['video_id']==k];boot.append(corr([x['response'] for x in b],[x['delta_loss'] for x in b]))
 res['loss|'+g]={'rho':corr([x['response'] for x in z],[x['delta_loss'] for x in z]),'source_bootstrap_ci':np.quantile(boot,[.025,.975]).tolist()}
(p/'paired_and_loss.json').write_text(json.dumps(res,indent=2));print(json.dumps(res))
