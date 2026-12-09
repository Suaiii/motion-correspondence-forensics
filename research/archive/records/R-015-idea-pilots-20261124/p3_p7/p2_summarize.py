import json,numpy as np
from pathlib import Path
O=Path('/root/autodl-tmp/cvpr27/runs/prelim_p2_native_20261125');out=[]
def auc(a,b,w):return float((((b[:,None]>a[None,:])+.5*(b[:,None]==a[None,:]))*w[:,None]*w[None,:]).sum()/w.sum()**2)
for strength in ['0.3','0.5','0.7']:
 for seed in range(3):
  scores={}
  for kind in ['single','shuffle','feature_diff','complete']:
   rs=[];foldauc=[]
   for fold in range(5):
    r=json.load(open(O/'readouts'/strength/f'fold{fold}'/f'{kind}_seed{seed}.json'));rs+=r['test'];aa=np.array([x['logit'] for x in r['test'] if x['label']==0]);bb=np.array([x['logit'] for x in r['test'] if x['label']==1]);foldauc.append(auc(aa,bb,np.ones(len(aa))))
   groups=sorted({x['source_group'] for x in rs});assert len(groups)==24 and len(rs)==48
   vals=np.array([[next(x['logit'] for x in rs if x['source_group']==g and x['label']==label) for label in [0,1]] for g in groups]);scores[kind]=vals
   rng=np.random.default_rng(0);boot=[]
   for _ in range(2000):
    w=np.bincount(rng.integers(24,size=24),minlength=24);boot.append(auc(vals[:,0],vals[:,1],w))
   out.append(dict(strength=strength,seed=seed,input=kind,auroc=auc(vals[:,0],vals[:,1],np.ones(24)),ci95=np.quantile(boot,[.025,.975]).tolist(),fold_auroc=foldauc))
  for r in out:
   if r['strength']!=strength or r['seed']!=seed:continue
   v=scores[r['input']];c=scores['complete'];rng=np.random.default_rng(0);ds=[]
   for _ in range(2000):
    w=np.bincount(rng.integers(24,size=24),minlength=24);ds.append(auc(v[:,0],v[:,1],w)-auc(c[:,0],c[:,1],w))
   r['delta_vs_complete']=r['auroc']-auc(c[:,0],c[:,1],np.ones(24));r['delta_ci95']=np.quantile(ds,[.025,.975]).tolist()
(O/'P2_READOUT_SUMMARY.json').write_text(json.dumps(dict(results=out,conditional_OOF_CI=True,unseen_generator_test=False,feature_diff_not_pixel_diff=True),indent=2))
