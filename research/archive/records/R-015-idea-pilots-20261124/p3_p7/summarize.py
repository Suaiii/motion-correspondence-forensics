import json,collections
from pathlib import Path
import numpy as np
O=Path('/root/autodl-tmp/cvpr27/runs/prelim_p3_p7_20261125')
rows=list(map(json.loads,(O/'predictions.jsonl').open()))
def auc(a,b,wa=None,wb=None):
 wa=np.ones(len(a)) if wa is None else wa;wb=np.ones(len(b)) if wb is None else wb
 if wa.sum()==0 or wb.sum()==0:return None
 a=np.array(a);b=np.array(b);return float((((b[:,None]>a[None,:])+.5*(b[:,None]==a[None,:]))*wb[:,None]*wa[None,:]).sum()/(wa.sum()*wb.sum()))
output=[]
for seed in range(3):
 for condition in sorted({r['condition'] for r in rows}):
  rs=[r for r in rows if r['seed']==seed and r['condition']==condition];base=[r for r in rows if r['seed']==seed and r['condition']=='original'];lookup={(r['generator'],r['source_video_id']):r for r in base}
  for g in ['HunyuanVideo','Wan2.1_same_vae','paired_V']:
   real_arm='paired_O' if g=='paired_V' else 'real'
   a=[r for r in rs if r['generator']==real_arm and (real_arm,r['source_video_id']) in lookup];b=[r for r in rs if r['generator']==g and (g,r['source_video_id']) in lookup]
   if not a or not b:continue
   # Same-source multiplicities shared among all paired arms.
   sources=sorted({r['source_video_id'] for r in a+b});idx={s:i for i,s in enumerate(sources)};rng=np.random.default_rng(0)
   av=[r['scores']['score'] for r in a];bv=[r['scores']['score'] for r in b];boot=[];dboot=[]
   abase=[lookup.get((real_arm,r['source_video_id'])) for r in a];bbase=[lookup.get((g,r['source_video_id'])) for r in b]
   complete=all(abase) and all(bbase)
   for k in range(2000):
    w=np.bincount(rng.integers(len(sources),size=len(sources)),minlength=len(sources));wa=w[[idx[r['source_video_id']] for r in a]];wb=w[[idx[r['source_video_id']] for r in b]];v=auc(av,bv,wa,wb)
    if v is None:continue
    boot.append(v)
    if complete:dboot.append(v-auc([r['scores']['score'] for r in abase],[r['scores']['score'] for r in bbase],wa,wb))
   result=dict(seed=seed,condition=condition,generator=g,real_sources=len(a),generated_sources=len(b),auroc=auc(av,bv),ci95=np.quantile(boot,[.025,.975]).tolist(),bootstrap='shared source multiplicity, 2000, seed0')
   if complete:result['paired_auroc_delta']=auc(av,bv)-auc([r['scores']['score'] for r in abase],[r['scores']['score'] for r in bbase])
   result['branches']={}
   for branch in ['score','z_artifact','z_semantic']:
    ba=[r['scores'][branch] for r in a];bb=[r['scores'][branch] for r in b]
    rng_branch=np.random.default_rng(0);bc=[];bd=[];drifts={'real':[],'generated':[]}
    for k in range(2000):
     w=np.bincount(rng_branch.integers(len(sources),size=len(sources)),minlength=len(sources));wa=w[[idx[r['source_video_id']] for r in a]];wb=w[[idx[r['source_video_id']] for r in b]]
     v=auc(ba,bb,wa,wb)
     if v is None:continue
     bc.append(v)
     if complete:
      oa=[r['scores'][branch] for r in abase];ob=[r['scores'][branch] for r in bbase];bd.append(v-auc(oa,ob,wa,wb))
      drifts['real'].append(float(np.average(np.array(ba)-oa,weights=wa)));drifts['generated'].append(float(np.average(np.array(bb)-ob,weights=wb)))
    result['branches'][branch]={'auroc':auc(ba,bb),'ci95':np.quantile(bc,[.025,.975]).tolist(),'paired_delta':auc(ba,bb)-auc([r['scores'][branch] for r in abase],[r['scores'][branch] for r in bbase]) if complete else None,'paired_delta_ci95':np.quantile(bd,[.025,.975]).tolist() if bd else None,'drift_ci95':{k:np.quantile(v,[.025,.975]).tolist() for k,v in drifts.items() if v}}
   result['role']='same_VAE_family_excluded_from_unseen_macro' if g=='Wan2.1_same_vae' else ('paired_VAE_operation_control' if g=='paired_V' else 'only_unseen_generator_in_pilot')
   if dboot:result['paired_auroc_delta_ci95']=np.quantile(dboot,[.025,.975]).tolist()
   result['mean_score_drift']={}
   for arm in [real_arm,g]:
    pairs=[(r,lookup[(arm,r['source_video_id'])]) for r in rs if r['generator']==arm and (arm,r['source_video_id']) in lookup]
    result['mean_score_drift'][arm]=float(np.mean([r['scores']['score']-v['scores']['score'] for r,v in pairs])) if pairs else None
   output.append(result)
(O/'SUMMARY.json').write_text(json.dumps({'pilot_only':True,'no_low_fpr_calibration':True,'development_exposed_receipt_first24_not_frozen_evaluation':True,'unseen_generators':['HunyuanVideo'],'same_vae_excluded':['Wan2.1_same_vae'],'results':output},indent=2))
