"""Summarize completed paired trajectories without treating seed × clip as independent."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_rgb_microdose import score
from audit_r016_cache_alignment import role
from p08_followup import inputs
from p08_overnight import read, report, verify_stamp
from paired_head_auc import auc_plan, weighted_auc
from r016_overnight_features import setup
from run import digest
from summarize_r016_cache_fix import frozen_cut
from train_temporal import make_scoring_model


def interval(point, rng, d, mask=None):
    # d[seed, draw] includes the unweighted original as draw zero.
    n=d.shape[0]; boots=d.shape[1]-1
    w=rng.multinomial(n,np.full(n,1/n),size=boots).T
    fixed=d[:,1:].mean(0); combined=(d[:,1:]*w).sum(0)/n
    active=np.isfinite(combined)&np.isfinite(fixed)
    if active.sum()<.9*boots: raise ValueError('Insufficient finite bootstrap draws')
    return dict(point=float(point),fixed_seed_ci95=np.quantile(fixed[active],[.025,.975]).tolist(),
                seed_and_ancestor_ci95=np.quantile(combined[active],[.025,.975]).tolist(),
                seed_points=d[:,0].tolist(),seed_sample_sd=float(d[:,0].std(ddof=1)) if n>1 else None,
                positive_seeds=int((d[:,0]>0).sum()), valid_draws=int(active.sum()))


def weights_for(n,draws,seed):
    rng=np.random.default_rng(seed)
    return np.vstack([np.ones(n,dtype=np.int16),rng.multinomial(n,np.full(n,1/n),size=draws)]).astype(np.int16)


def paired(steps,seeds,tables,bootstrap_seed):
    # Draw identifiers are reused across all heads, endpoints, roles and contrasts.
    result={}; diff={}; a,b=('i1d1','i1d0')
    def est(v):return interval(v[:,0].mean(),np.random.default_rng(bootstrap_seed),v)
    for step in steps:
        result[str(step)]={}
        for k in tables[seeds[0],a,step]:
            left,right=(np.stack([tables[s,arm,step][k] for s in seeds]) for arm in (a,b))
            diff[step,k]=left-right
            result[str(step)][k]={a:est(left),b:est(right),'snn_minus_continuous':est(left-right)}
    u,v=steps
    result['3060_minus_918']={k:{'gap_change':est(diff[v,k]-diff[u,k]),**{
        arm:est(np.stack([tables[s,arm,v][k]-tables[s,arm,u][k] for s in seeds])) for arm in (a,b)}}
        for k in tables[seeds[0],a,u]}
    return result


def evaluate_clean(logits,cut,roles,group,w):
    table={}
    real=roles=='real'
    for g in ('HunyuanVideo','Wan2.1'):
        mask=real|(roles==g)
        spec=auc_plan(logits[mask],~real[mask],group[mask]); table['auroc_'+g]=np.concatenate([weighted_auc(spec,w[i:i+32]) for i in range(0,len(w),32)])
    table['auroc_macro']=np.mean(list(table.values()),axis=0)
    for al,c in cut.items():
        predicted=logits>c['threshold']
        for g in ('real','HunyuanVideo','Wan2.1'):
            mask=roles==g
            x=np.bincount(group[mask],weights=predicted[mask],minlength=w.shape[1]); table[f'{al}/{g}']=(w@x)/mask.sum()
    return table


def evaluate_micro(cal, views, roles, w, match=None):
    table={}
    for alpha in (.01,.05):
        cut=frozen_cut(cal,alpha); clean=views['zero']>cut; y=roles!='real'; clean_wrong=clean!=y
        for label,value in views.items():
            if label=='zero':continue
            z=value>cut; wrong=z!=y; plus=~clean_wrong&wrong; minus=clean_wrong&~wrong
            base=f'{alpha}/{label}'
            def rate(v):return w@v.reshape(-1,3).mean(1)/w.shape[1]
            raw=dict(flip=plus|minus,harm=plus,correction=minus,net=plus.astype(float)-minus)
            for j,g in enumerate(('real','HunyuanVideo','Wan2.1')):
                table[f'{base}/clean/{g}']=w@clean[j::3].astype(float)/w.shape[1]
                table[f'{base}/perturbed/{g}']=w@z[j::3].astype(float)/w.shape[1]
                table[f'{base}/change/{g}']=w@(z[j::3].astype(float)-clean[j::3])/w.shape[1]
                for name,val in raw.items(): table[f'{base}/{name}/{g}']=w@val[j::3].astype(float)/w.shape[1]
            for name,val in raw.items():table[f'{base}/{name}']=rate(val)
            if match is not None:
                mask=match[alpha]; denominator=rate(mask)
                with np.errstate(divide='ignore',invalid='ignore'):
                    table[f'{base}/boundary_matched_flip']=rate(raw['flip']&mask)/denominator
                table[f'{base}/boundary_matched_fraction']=denominator
    return table


def score_new(exact,features,items):
    ans={}
    for (seed,arm,step),(stamp,_,_) in items.items():
        model=make_scoring_model(arm,exact,2.).cuda().eval()
        model.load_state_dict(torch.load(stamp/'checkpoint.pt',map_location='cpu',weights_only=True)['model'])
        pred,_=score({seed:{a:(model,) for a in ('i1d0','i1d1')}},features,.02,False)
        ans[seed,arm,step]=pred[str(seed)][arm]
        del model
    return ans


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('train_config',type=Path);p.add_argument('assay_config',type=Path);p.add_argument('training_commit');p.add_argument('analysis_commit');p.add_argument('--mode',choices=('clean','micro'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    cfg=read(a.train_config); exact,prior=inputs(cfg);del prior
    plan,v3,_=setup(a.assay_config);base=Path(cfg['run']);steps=cfg['checkpoints'];rows=exact['rows']
    ix=np.array([i for i,r in enumerate(rows) if r['split']=='development_test']);dev=[rows[i] for i in ix]
    roles=np.array([role(r) for r in dev]);ancestor,group=np.unique([r['ancestor_id'] for r in dev],return_inverse=True)
    key=dict(run=cfg['run'],config_sha256=digest(a.train_config),code_commit=a.training_commit,
             cache_sha256=cfg['views']['exact']['sha256'],torch_version=str(torch.__version__))
    items={}; matrix={}
    for s in cfg['seeds']:
        matrix[str(s)]={}
        for arm in cfg['arms']:
            dest=base/'curves'/f'seed{s}'/arm
            matrix[str(s)][arm]={'checkpoints':{},'completion':read(dest/'complete.json') if (dest/'complete.json').exists() else None}
            for u in steps:
                stamp=dest/f'update{u}'
                if not (stamp/'receipt.json').is_file():continue
                rec=verify_stamp(dest,dict(**key,atan_backward='triton' if arm=='i1d1' else 'torch',seed=s,arm=arm,protocol='paired'),u)
                with np.load(stamp/'scores.npz') as f:
                    if not np.array_equal(ix,f['dev_indices']):raise ValueError('Development rows differ')
                    dv,ca=f['exact'],f['calibration']
                items[s,arm,u]=(stamp,rec,(dv,ca)); matrix[str(s)][arm]['checkpoints'][str(u)]={
                    k:v for k,v in rec.items() if k not in ('first_step',)}
    seeds=[s for s in cfg['seeds'] if all((s,j,k) in items for j in cfg['arms'] for k in steps)]
    failures=read(base/'queue_failures.json') if (base/'queue_failures.json').exists() else []
    result=dict(**key,analysis_commit=a.analysis_commit,analysis_mode=a.mode,matrix=matrix,paired_seeds=seeds,
                unresolved_pairs=sorted(set(cfg['seeds'])-set(seeds)),recorded_failures=failures)
    if not seeds:report(a.output,result);return
    items={k:v for k,v in items.items() if k[0] in seeds}
    rng=cfg['bootstrap_seed']; draws=cfg['bootstrap_draws']; tables={}
    if a.mode=='clean':
        w=weights_for(len(ancestor),draws,rng)
        for tag,(_,rec,(dv,_)) in items.items():tables[tag]=evaluate_clean(dv,rec['thresholds'],roles,group,w)
    else:
        where=Path(plan['output'])/'seed_replication'; rec=read(where/'features_receipt.json')
        result['features_receipt']=rec
        if not rec['dose_admission']:
            result['skipped']='Failed input dose admission; clean analysis remains eligible'; report(a.output,result);return
        if digest(where/'features.pt')!=rec['artifact_sha256']:raise ValueError('Feature cache hash mismatch')
        pack=torch.load(where/'features.pt',map_location='cpu',weights_only=True); indices=np.array(pack['indices']);pidx=np.searchsorted(ix,indices)
        micro=[rows[i] for i in indices]; roles=np.array([role(r) for r in micro]);groups=[r['ancestor_id'] for r in micro]
        if np.any(ix[pidx]!=indices) or list(roles[:3])!=['real','HunyuanVideo','Wan2.1'] or any(groups[j:j+3]!=[groups[j]]*3 for j in range(0,len(groups),3)):
            raise ValueError('Wrong independent ancestor layout')
        if len(set(groups))!=200:raise ValueError('Wrong independent denominators')
        w=weights_for(200,draws,rng)
        with Path(cfg['gpu_lock']).open('r+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX); values=score_new(exact,pack['features'],items)
        max_zero={}
        for s in seeds:
            for u in steps:
                arms=cfg['arms']; zs=[values[s,j,u]['zero'] for j in arms]; cs=[items[s,j,u][2][1] for j in arms]; masks={}
                for i,j in enumerate(arms):
                    ref=items[s,j,u][2][0][pidx]; max_zero[f'{s}/{j}/{u}']=float(np.max(abs(ref-zs[i])))
                    if max_zero[f'{s}/{j}/{u}']>v3['zero_tolerance'] or any(np.any((ref>frozen_cut(cs[i],a))!=(zs[i]>frozen_cut(cs[i],a))) for a in (.01,.05)):
                        raise ValueError(f'Replay zero-dose score changed: {s}/{j}/{u}')
                for a0 in (.01,.05):
                    cuts=[frozen_cut(c,a0) for c in cs]; margin=[(z-cut)/(np.quantile(c,.75)-np.quantile(c,.25)) for z,cut,c in zip(zs,cuts,cs)]
                    masks[a0]=((zs[0]>cuts[0])==(zs[1]>cuts[1]))&(np.abs(margin[0]-margin[1])<=.25)
                for i,j in enumerate(arms):tables[s,j,u]=evaluate_micro(cs[i],values[s,j,u],roles,w,masks)
        result['max_zero_delta']=max_zero
    result['estimates']=paired(steps,seeds,tables,rng+1); result['bootstrap_draws']=draws
    if a.mode=='micro':
        e=result['estimates']['3060']['0.05/phase_0.125/flip']['snn_minus_continuous']; l,h=e['seed_and_ancestor_ci95']; limit=.03
        result['primary_decision']=dict(point=e['point'],ci95=[l,h],meaningful_boundary=limit,
                                       excess_supported=l>0,meaningful_confirmed=l>=limit,meaningful_excluded=h<limit)
    report(a.output,result)


if __name__=='__main__':main()
