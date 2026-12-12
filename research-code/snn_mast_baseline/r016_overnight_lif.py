"""Fixed-weight input LIF counterfactuals with matched actual bin crossings."""
import argparse
from collections import defaultdict, deque
import fcntl
import hashlib
import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from audit_rgb_microdose import HEADS, score as original_score, phase_zero_check, rms
from e2_phase import load_models
from p08_followup import inputs
from p08_overnight import read, report
from r016_overnight_features import archived, extract, setup
from run import digest
from summarize_r016_cache_fix import frozen_cut


def natural(model, projected, reference=None, mask=None, mode=None):
    threshold=model.log_threshold.exp().clamp(.05,10)[None,:,None,None,None]
    tau=(2*model.log_tau.exp()).clamp(1,20)[None,:,None,None,None]
    pot=torch.zeros_like(projected[:,0]); vals=[]; membranes=[]; spikes=[]
    for t,x in enumerate(projected.unbind(1)):
        pot=x+(1-tau.reciprocal())*pot if model.integrate else x
        v=pot/threshold; sp=model.activate(v); membranes.append(v); spikes.append(sp)
        repl=torch.where(mask[:,t],reference[:,t],sp) if mask is not None else sp
        vals.append(repl if mode in ('output','joint') else sp)
        pot=pot-(repl if mode in ('reset','joint') else sp)*threshold
    return torch.stack(vals,1),torch.stack(membranes,1),torch.stack(spikes,1)


def forward(model,x, *, reference=None,mask=None,mode=None):
    seen={}
    def dynamics(projected):
        value,seen['membrane'],seen['spikes']=natural(model,projected,reference,mask,mode)
        return value
    def record(key):
        def hook(_m,_x,y): seen[key]=y[0] if isinstance(y,tuple) else y
        return hook
    hooks=[m.register_forward_hook(record(k)) for k,m in [('fusion',model.fusion),('block1',model.blocks[0])]]
    try:
        with patch.object(model,'input_dynamics',dynamics):
            seen['readout'],_=model.temporal_features(x)
            value=model.auxiliary_head(seen['readout']).flatten()
    finally:
        for h in hooks: h.remove()
    return value,seen


def matched(a,b,seed,margin):
    dims=a['spikes'].shape
    delta=((b['spikes']-a['spikes'])*4).round().to(torch.int8).cpu().numpy()
    uv=a['membrane']; near=((uv-(uv.floor().clamp(0,3)+.5)).abs()<=margin).cpu().numpy()
    near_mask=np.zeros(dims,dtype=bool); far_mask=np.zeros(dims,dtype=bool); cover=[]
    rng=np.random.default_rng(seed)
    for i in range(dims[0]):
        left=np.argwhere((delta[i]!=0)&near[i]); right=np.argwhere((delta[i]!=0)&~near[i]); buckets=defaultdict(deque)
        channel=lambda x:int(x[1])*dims[3]+int(x[2])
        def info(x): return (int(x[0]),channel(x),int(delta[(i,*x)]))
        for j in rng.permutation(len(right)):
            buckets[info(right[j])].append(j)
        pending=[]; comparisons=[]
        for j in rng.permutation(len(left)):
            k=info(left[j]); box=buckets[k]
            if box: comparisons.append((j,box.popleft()))
            else: pending.append(j)
        for j in pending:
            t,c,d=info(left[j]); candidate=[k for k,v in buckets.items() if v and k[2]==d]
            if candidate:
                best=min(candidate,key=lambda k:(abs(t-k[0]),k[1]!=c,abs(c-k[1]),k)); comparisons.append((j,buckets[best].popleft()))
        exact=0; same_time=0; same_channel=0
        for j,k in comparisons:
            l,r=left[j],right[k]; ll,rr=info(l),info(r)
            if ll[2]!=rr[2]: raise ValueError('Mismatched direction or magnitude')
            near_mask[(i,*l)]=True; far_mask[(i,*r)]=True
            exact+=ll==rr; same_time+=ll[0]==rr[0]; same_channel+=ll[1]==rr[1]
        cover.append(dict(near=len(left),far=len(right),matched=len(comparisons),exact=exact,
                          same_time=same_time,same_channel=same_channel,unmatched_near=len(left)-len(comparisons)))
    return torch.from_numpy(near_mask).to(uv.device),torch.from_numpy(far_mask).to(uv.device),cover


def counts(clean,orig,new,target):
    valid=clean==target; error=new!=target
    return dict(flip=clean!=new,harm=valid&error,correction=~valid&~error,
                net=error.astype(np.int8)-(~valid),saved=(orig!=target)&~error,
                introduced=(orig==target)&error,lost_correction=(orig==target)&~valid&error,
                positive=new)


def summarize(obj,plan):
    n=len(obj['labels'])//3
    y=np.array(obj['labels'],dtype=bool)
    scenarios=list(obj['per_seed'].values())[0]
    rng=np.random.default_rng(plan['bootstrap_seed']); w=rng.multinomial(n,np.full(n,1/n),size=plan['bootstrap_draws'])
    def estimate(arr):
        x=np.asarray(arr).reshape(3,n,-1).mean(0).mean(-1)
        return dict(point_pp=float(100*x.mean()),ci95_pp=(100*np.quantile(w@x/n,[.025,.975])).tolist())
    summary={}
    for view,alpha in itertools.product(scenarios,('0.05','0.01')):
        per={}; diffs=defaultdict(list); matched_diffs=[]; cover=defaultdict(int)
        for seed,all_views in obj['per_seed'].items():
            p=all_views[view]; cutoff=obj['cuts'][seed][alpha]; c=np.array(p['zero'])>cutoff; o=np.array(p['original'])>cutoff
            per[seed]={}; indicators={}
            for name,v in p['interventions'].items():
                z=np.array(v['score'])>cutoff; indicators[name]=counts(c,o,z,y)
                per[seed][name]={k:int(v.sum()) for k,v in indicators[name].items() if k!='positive'}
                per[seed][name]['positive_by_role']=[int(z[j::3].sum()) for j in range(3)]
                per[seed][name]['median_drift']={k:float(np.median(x)) for k,x in v['drift'].items()}
            indicators['original']=counts(c,o,o,y)
            per[seed]['original']={k:int(v.sum()) for k,v in indicators['original'].items() if k!='positive'}
            per[seed]['original']['positive_by_role']=[int(o[j::3].sum()) for j in range(3)]
            for k in p['coverage'][0]: cover[k]+=sum(e[k] for e in p['coverage'])
            for mode in ('output','reset','joint'):
                near,far=indicators['near_'+mode],indicators['far_'+mode]
                for k in near:
                    rows=near[k].astype(float)-far[k]
                    if k=='positive':
                        for j in range(3): diffs[mode,f'positive_role_{j}'].append(rows[j::3])
                    else: diffs[mode,k].append(rows)
            valid=np.array([r['matched']>0 for r in p['coverage']]); net=indicators['near_joint']['net']-indicators['far_joint']['net']
            matched_diffs.append(dict(n=int(valid.sum()),net_pp=float(100*net[valid].mean()) if valid.any() else None))
        summary[view,alpha]=dict(coverage=dict(cover),per_seed=per,near_minus_far={m:{k:estimate(v) for (j,k),v in diffs.items() if j==m}
                         for m in ('output','reset','joint')},matched_subset=matched_diffs)
    main=summary['phase_0.125','0.05']; q=main['near_minus_far']['joint']['net']; n0=main['coverage']['near']; m=main['coverage']['matched']
    release=(n0>0 and m/n0>=plan['lif_min_matched_event_fraction'] and q['point_pp']<=-plan['lif_support_pp'] and q['ci95_pp'][1]<0)
    return dict(results={f'{v}/{a}':r for (v,a),r in summary.items()},release_independent_confirmation=release)


@torch.inference_mode()
def evaluate(exact,heads,plan,v3,name,base):
    where=base/name; pack=torch.load(where/'features.pt',map_location='cpu',weights_only=True)
    x=pack['features']; rows=[exact['rows'][i] for i in pack['indices']]
    baseline,_=original_score(heads,x,v3['near_threshold'],False)
    archive=defaultdict(dict); zero=phase_zero_check(baseline,archive,heads,rows,pack['indices'],v3)
    if not zero['passed']: raise ValueError(f'Zero-dose scores differ from archived exact cache: {zero}')
    if name in ('old_pilot','old_holdout'):
        old=archived(plan,name)
        for seed,h in baseline.items():
            for arm,z in h.items():
                for view,a in z.items():
                    original=np.asarray(old['scores'][seed][arm][view])
                    if np.max(abs(a-original))>v3['zero_tolerance']:
                        raise ValueError('Frozen v3 scores did not reproduce')
        if name=='old_holdout':
            actual={arm:[int(((baseline[str(s)][arm]['zero']>archive[str(s)][arm]['cuts']['0.05'])!=
                             (baseline[str(s)][arm]['phase_0.125']>archive[str(s)][arm]['cuts']['0.05'])).sum())
                         for s in (17,29,43)] for arm in HEADS}
            if actual!={'i1d1':[10,3,14],'i1d0':[0,1,3]}: raise ValueError('Old 5% flips changed')
    detail=dict(labels=[r['label'] for r in rows],cuts={},per_seed={},controls=dict(empty=0.,last_reset=0.,natural=0.))
    for seed,h in heads.items():
        key=str(seed); model=h['i1d1'][0]; iqr=archive[key]['i1d1']['cal_iqr']
        detail['cuts'][key]={str(a):float(frozen_cut(h['i1d1'][1],a)) for a in (.01,.05)}
        detail['per_seed'][key]={}
        for view in ('phase_0.125','noise_0.125'):
            all_int={f'{where}_{mode}':dict(score=[],drift=defaultdict(list)) for where,mode in itertools.product(('near','far'),('output','reset','joint'))}
            track=dict(zero=baseline[key]['i1d1']['zero'].tolist(),original=baseline[key]['i1d1'][view].tolist(),coverage=[],interventions=all_int)
            for start in range(0,len(rows),8):
                k=min(8,len(rows)-start)
                batch=lambda v:torch.cat([x[v][start:start+k],x[v][start+k-1:start+k].expand(8-k,*x[v].shape[1:])]).cuda()
                q,p=batch('zero'),batch(view); zero_pred,clean=forward(model,q); orig,t=forward(model,p)
                control_delta=float(np.max(abs(orig[:k].cpu().numpy()-baseline[key]['i1d1'][view][start:start+k])))
                detail['controls']['natural']=max(detail['controls']['natural'],control_delta)
                match_seed=int.from_bytes(hashlib.sha256(f"{plan['match_seed']}:{seed}:{view}:{start}".encode()).digest()[:8],'big')
                near,far,coverage=matched(clean,t,match_seed,v3['near_threshold']); track['coverage']+=coverage[:k]
                # Negative controls run on every batch, including the padded tail.
                last=near.clone(); last[:,:-1]=False
                for label,mask in [('empty',torch.zeros_like(near)),('last_reset',last)]:
                    got,_=forward(model,p,reference=clean['spikes'],mask=mask,mode='reset')
                    detail['controls'][label]=max(detail['controls'][label],(got-orig).abs().max().item())
                for choice,mask in [('near',near),('far',far)]:
                    for mode in ('output','reset','joint'):
                        z,obs=forward(model,p,reference=clean['spikes'],mask=mask,mode=mode)
                        item=all_int[f'{choice}_{mode}']; item['score']+=z[:k].cpu().tolist()
                        for layer in ('fusion','block1','readout'):
                            item['drift'][layer]+=(rms((obs[layer]-clean[layer]).reshape(len(z),-1))/(rms(clean[layer].reshape(len(z),-1))+1e-8))[:k].cpu().tolist()
                        item['drift']['logit_iqr']+=((z-zero_pred).abs()/iqr)[:k].cpu().tolist()
            detail['per_seed'][key][view]=track
            print(name,seed,view,flush=True)
    if detail['controls']['empty']!=0 or detail['controls']['last_reset']!=0 or detail['controls']['natural']>v3['zero_tolerance']:
        raise ValueError(f"Invalid LIF counterfactual controls: {detail['controls']}")
    report(where/'lif_detail.json',detail)
    return dict(**summarize(detail,plan),controls=detail['controls'],zero=zero,detail_sha256=digest(where/'lif_detail.json'),
                weights={str(k):v['i1d1'][-1] for k,v in heads.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('cohort_commit');p.add_argument('commit');a=p.parse_args()
    plan,v3,e2=setup(a.config);base=Path(plan['output']);torch.set_num_threads(2)
    torch.manual_seed(v3['noise_seed']);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    exact,other=inputs(e2);del other
    key=dict(code_commit=a.cohort_commit,config_sha256=digest(a.config),cache_sha256=e2['views']['exact']['sha256'])
    with Path(e2['gpu_lock']).open('r+') as f:
        fcntl.flock(f,fcntl.LOCK_EX); heads=load_models(e2,exact)
        for name in ('old_pilot','old_holdout','lif_confirmation'):
            if name=='lif_confirmation' and not result['release_independent_confirmation']: break
            result_path=base/name/'lif_summary.json'
            if result_path.exists():
                result=read(result_path)
                if result['analysis_commit']!=a.commit or result['detail_sha256']!=digest(base/name/'lif_detail.json'):
                    raise ValueError('Existing LIF result identity mismatch')
                continue
            rec=extract(exact,plan,v3,e2,base,key,name)
            if not rec['dose_admission']:
                report(base/name/'lif_admission_failure.json',rec);break
            result=evaluate(exact,heads,plan,v3,name,base)
            report(result_path,dict(**result,analysis_commit=a.commit,feature_receipt_sha256=digest(base/name/'features_receipt.json')))
            print(name,'mechanism result saved',result['release_independent_confirmation'],flush=True)


if __name__=='__main__':main()
