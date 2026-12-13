"""Audit sealed A pairs and calculate paired ancestor/seed intervals, CPU only."""
import argparse
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from core import CACHE, PATHS, PROJECT, ROOT, ROLES, SUMMARY, atomic, order_for, read, report, require, role, sha


def ws(n, draws, rng):
    return np.vstack((np.ones(n,dtype=np.int16),rng.multinomial(n,np.full(n,1/n),size=draws).astype(np.int16)))


def auc(x, y, group, w):
    # Work in stable score order, combining tied observations before assigning half credit.
    order=np.argsort(x,kind='stable'); z=x[order]; y=y[order]; group=group[order]
    first=np.r_[0,np.where(z[1:]!=z[:-1])[0]+1]; out=[]
    for i in range(0,len(w),96):
        weights=w[i:i+96,group]; neg=np.add.reduceat(weights*~y,first,axis=1); pos=np.add.reduceat(weights*y,first,axis=1)
        num=((2*neg.cumsum(1)-neg)*pos).sum(1)
        out.append(num/(2*neg.sum(1)*pos.sum(1)))
    return np.concatenate(out)


def weighted(v,w):
    # Integer reductions avoid BLAS thread oversubscription and rounding.
    return np.einsum('ij,j->i',w,v.astype(np.int16),dtype=np.int32)/w.shape[1]


def thresholds(cal, weights, target):
    order=np.argsort(cal,kind='stable'); rank=int(np.ceil((1-target)*len(cal)))
    return cal[order][(weights[:,order].cumsum(1)<rank).sum(1)]


def weighted_compare(a, b, cut, group, w, real, event):
    # Chunk variable thresholds for secondary calibration resampling only.
    out=[]
    for i in range(0,len(w),128):
        c=cut[i:i+128,None]; aa=a>c; bb=b>c
        z=bb if event=='positive' else ((aa==real)&(bb!=real) if event=='corrected' else ((aa!=real)&(bb==real)))
        out.append(np.einsum('ij,ij->i',w[i:i+128,group],z,dtype=np.int32)/w.shape[1])
    return np.concatenate(out)


def measure(y, cal, cuts, roles, group, w, cw):
    roleset={r:roles==r for r in ROLES}; real=roleset['real']; nn=len(w); paths={}
    for name, rows in zip(PATHS,y.transpose(1,0,2)):
        au={}
        for r in ROLES[1:]:
            visible=real|roleset[r]; positive=~real[visible]
            values=[auc(x[visible],positive,group[visible],w) for x in (rows[:1] if name=='O' else rows)]
            au[r]=np.mean(values,axis=0)
        entry={f'auc/{r}':v for r,v in au.items()};entry['auc/macro']=np.mean(list(au.values()),axis=0)
        for target,c in cuts.items():
            cc=thresholds(cal,cw,float(target))
            for label in ('positive','new_error','corrected'):
                for r,mask in roleset.items():
                    ix=np.flatnonzero(mask); ix=ix[np.argsort(group[ix])]
                    original=y[0,0,ix]; orig=original>c; actual=r!='real'
                    idx=group[ix]; fixed=[]; cal_sens=[]
                    for v in (rows[:1] if name=='O' else rows):
                        z=v[ix]>c
                        val=z if label=='positive' else ((orig!=actual)&(z==actual) if label=='corrected' else ((orig==actual)&(z!=actual)))
                        fixed.append(weighted(val,w))
                        if label=='positive': cal_sens.append(weighted_compare(original,v[ix],cc,idx,w,r=='real',label))
                    entry[f'{target}/{label}/{r}']=np.mean(fixed,axis=0)
                    if cal_sens: entry[f'resampled_cal/{target}/{label}/{r}']=np.mean(cal_sens,axis=0)
                macro_roles=ROLES[1:] if label=='positive' else ROLES
                for prefix in ('','resampled_cal/') if label=='positive' else ('',):
                    k=f'{prefix}{target}/{label}/';entry[k+'macro']=np.mean([entry[k+r] for r in macro_roles],axis=0)
        require(all(v.shape==(nn,) and np.isfinite(v).all() for v in entry.values()),'Nonfinite metrics'); paths[name]=entry
    return paths


def contrast(m, metric):
    o,r,h,j=(m[k][metric] for k in PATHS)
    return dict(O=o,R=r,H=h,J=j,O_minus_H=o-h,O_minus_R=o-r,O_minus_J=o-j,interaction=h+r-j-o)


def inference(z,weights):
    point=z[:,0]; fixed=z[:,1:].mean(0); full=(z[:,1:]*weights).sum(0)/len(point)
    loo=[float((point.sum()-p)/(len(point)-1)) for p in point] if len(point)>1 else []
    return dict(point=float(point.mean()),ci95=np.quantile(full,[.025,.975]).tolist(),fixed_seed_ci95=np.quantile(fixed,[.025,.975]).tolist(),
                by_seed=point.tolist(),leave_one_out=loo,positive_pairs=int(np.count_nonzero(point>0)))


def run(config,code,output,smoke=False):
    clock=monotonic(); torch.set_num_threads(2); c=read(config)
    require(sha(CACHE)==c['cache_sha256'] and sha(SUMMARY)==c['summary_sha256'],'Locked cache and training summary mismatch')
    summary=read(SUMMARY); root=ROOT/'mech_a'/c['run_id']; seeds=c['seeds'][:1] if smoke else c['seeds']
    rows=torch.load(CACHE,weights_only=True,map_location='cpu',mmap=True)['rows']
    idx=np.array([i for i,r in enumerate(rows) if r['split']==c['split']]); dev=[rows[i] for i in idx]; roles=np.array([role(r) for r in dev]); ancestors,group=np.unique([r['ancestor_id'] for r in dev],return_inverse=True)
    n=len(ancestors);require(n==c['ancestors'] and all(np.array_equal(np.sort(group[roles==r]), np.arange(n)) for r in ROLES),'Missing ancestor roles')
    require(Counter(r['split'] for r in rows)=={'train':1197,'calibration':400,'development_test':3000} and len({(r['split'],r['ancestor_id']) for r in rows})==len({r['ancestor_id'] for r in rows}), 'Split crossover')
    draws=c['bootstrap_draws'] if not smoke else 32
    rng=np.random.default_rng(c['bootstrap_seed']); w=ws(n,draws,rng); cw=ws(400,draws,rng); sw=ws(len(seeds),draws,rng)[1:].T
    sample_sha=hashlib.sha256(''.join(r['sample_id']+'\n' for r in dev).encode()).hexdigest(); hashes=set(); rows_by={}; seals={}; timings={}; failures=[]
    perm=np.array([order_for(r['sample_id'],c['permutation_salt'],c['permutations']) for r in dev],dtype='<i8').transpose(1,0,2).copy()
    expected_perm=hashlib.sha256(perm.tobytes()).hexdigest()
    for seed in seeds:
        d=root/f'seed{seed}'; ready=read(d/'ready.json'); queue=read(d/'queue.json'); rpath=d/'scores.npz'; product=sha(rpath)
        require(ready['seed']==seed and ready['code_commit']==code and ready['cache_sha256']==c['cache_sha256'] and ready['summary_sha256']==c['summary_sha256'] and ready['config_sha256']==sha(config) and ready['ordered_sample_sha256']==sample_sha and ready['paths']==list(PATHS) and ready['n']==len(idx),'Replay identity')
        seal=sha(d/'ready.json'); require(queue['exit']==0 and queue['receipt_sha256']==seal and product==ready['scores_sha256'],'Completion hash differs')
        hashes.add(ready['permutation_sha256']); seals[str(seed)]=dict(ready_sha256=seal, scores_sha256=product,
                  timing_sha256=sha(d/'queue.json'),axes=['permutation','path','sample'],shape=[4,4,len(idx)],arms={})
        with np.load(rpath,allow_pickle=False) as f:
            require(np.array_equal(f['indices'],idx),'Sealed replay row order')
            for arm in c['arms']:
                rec=summary['matrix'][str(seed)][arm]['checkpoints']['918']; source=PROJECT/summary['run']/'curves'/f'seed{seed}'/arm/'update918/scores.npz'
                require(sha(source)==rec['scores_sha256']==ready['arms'][arm]['original_scores_sha256'] and rec['checkpoint_sha256']==ready['arms'][arm]['checkpoint_sha256'],'Source score or model identity differs')
                y=f[arm]; cuts={k:v['threshold'] for k,v in rec['thresholds'].items()}
                with np.load(source,allow_pickle=False) as zz:
                    cal=zz['calibration']; ref=zz['exact']; require(np.array_equal(zz['dev_indices'],idx),'Source order differs')
                require(y.shape==(4,4,len(idx)) and np.isfinite(y).all() and np.array_equal(y[:,0],np.broadcast_to(y[0,0],(4,len(idx)))),'Replay shape or O differs by perm')
                absmax=float(np.max(np.abs(y[0,0]-ref))); require(absmax==ready['arms'][arm]['comparison_max'] and absmax<=c['score_atol'] and all(np.array_equal(y[0,0]>cut,ref>cut) for cut in cuts.values()),'Original numerical admission fails')
                rows_by[seed,arm]=measure(y,cal,cuts,roles,group,w,cw)
                for r in (*ROLES[1:],'macro'):
                    require(abs(rows_by[seed,arm]['O'][f'auc/{r}'][0]-rec['auroc'][r])<=1e-12,'O AUROC differs from archived raw estimate')
                seals[str(seed)]['arms'][arm]={k:ready['arms'][arm][k] for k in ('comparison_max','shared_max','zero_frozen_decision_changes','shared_sha256','checkpoint_sha256','peak_allocated_bytes')}
        timings[str(seed)]=dict(queue=queue,replay_io_setup_s=ready['io_setup_seconds'],replay_elapsed_s=ready['elapsed_seconds'],replay_gpu_s=sum(x['gpu_seconds'] for x in ready['arms'].values()),uuid=ready['uuid'],disk_free=ready['free_bytes'])
        failures.extend(dict(seed=seed,attempt=p.parent.name,**{k:v for k,v in read(p).items() if k in ('error','exit','start','finish')}) for p in sorted(d.glob('attempt*/failed.json')))
        print(seed,'CPU analyzed',flush=True)
    require(hashes=={expected_perm},'Permutations differ from the registered file order')
    metrics={}; results_by_seed=io.StringIO(); cw_csv=csv.writer(results_by_seed,lineterminator='\n');cw_csv.writerow(('metric','arm','contrast','seed','point','leave_one_out_point'))
    for metric in rows_by[seeds[0],c['arms'][0]]['O']:
        table={arm:{contrast_key:np.stack([contrast(rows_by[s,arm],metric)[contrast_key] for s in seeds]) for contrast_key in contrast(rows_by[seeds[0],arm],metric)} for arm in c['arms']}
        a,b=c['arms']; table['SNN_minus_continuous']={k:table[a][k]-table[b][k] for k in table[a]}
        metrics[metric]={arm:{k:inference(v,sw) for k,v in entries.items()} for arm,entries in table.items()}
        for arm,entries in metrics[metric].items():
            for k,v in entries.items():
                for i,s in enumerate(seeds): cw_csv.writerow((metric,arm,k,s,v['by_seed'][i],v['leave_one_out'][i] if not smoke else ''))
    primary=metrics['auc/macro']; p,q=primary['i1d1']['O_minus_H'],primary['SNN_minus_continuous']['O_minus_H']; decision=not smoke and all(v['ci95'][0]>0 and min(v['leave_one_out'])>0 for v in (p,q))
    output.mkdir(exist_ok=False); atomic(output/'by_seed.csv',lambda f:f.write(results_by_seed.getvalue().encode()));
    report(output/'summary.json',dict(replay_commit=code,config_sha256=sha(config),permutation_sha256=hashes.pop(),ordered_sample_sha256=sample_sha,
           files=seals,timings=timings,failures=failures,seeds=seeds,bootstrap_draws=draws,ancestors=n,metrics=metrics,
           suggest_integration_ablation=decision,cpu_wall_s=monotonic()-clock))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path);parser.add_argument('replay_code');parser.add_argument('out',type=Path);parser.add_argument('--smoke',action='store_true');a=parser.parse_args();run(a.config,a.replay_code,a.out,a.smoke)
