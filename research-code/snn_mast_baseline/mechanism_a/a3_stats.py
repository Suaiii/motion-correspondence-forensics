"""Paired A3 inference; all score payloads stay on the project server."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from core import CACHE, PROJECT, SUMMARY, ROLES, read, report, require, sha
from a3_cohort import locked
from audit_primary import auc_rank
from analyze import inference, thresholds, ws


def operating(x, w, cut):
    return np.concatenate([(z*(x>cc[:,None])).sum(1)/len(x)
                           for z,cc in zip(np.array_split(w,32),np.array_split(cut,32))])


def matched(x, w, alpha):
    o=np.argsort(-x[0],kind='stable'); first=np.r_[0,np.flatnonzero(np.diff(x[0,o]))+1]
    cuts=x[0,o[first]]; out=[[],[]]
    for z in np.array_split(w,48):
        n=np.add.reduceat(z[:,o],first,axis=1).cumsum(1); mass=alpha*len(o)
        i=(n>mass).argmax(1); r=np.arange(len(z)); prev=np.where(i,n[r,np.maximum(i-1,0)],0)
        frac=(mass-prev)/(n[r,i]-prev); cut=cuts[i,None]
        for p in range(2):out[p].extend((z*((x[p+1]>cut)+(x[p+1]==cut)*frac[:,None])).sum(1)/len(o))
    return list(map(np.asarray,out))


def audit_arm(root,c,seed,arm,rec,done,stamp):
    require(rec['arm']==arm and rec['seed']==seed and rec['update']==done['stop']==918 and rec['tau_inactive'] and done['exit_code']==0,'Invalid new endpoint')
    require(rec['config_sha256']==done['config_sha256'] and done['receipts']['918']==sha(stamp/'receipt.json') and sha(stamp/'checkpoint.pt')==rec['checkpoint_sha256'],'New-arm checkpoint provenance')
    v=read(stamp.parent/'audit.json'); q=read(root/'jobs'/f'{seed}-{arm}-full.json')
    require(v['pass_'] and v['receipt_sha256']==done['receipts']['918'] and q['exit']==0,'Missing trajectory/queue audit')
    return dict(receipt_sha256=done['receipts']['918'],checkpoint_sha256=rec['checkpoint_sha256'],scores_sha256=rec['scores_sha256'],audit=v,queue=q,visits=rec['visits'],peak_allocated_bytes=rec['peak_allocated_bytes'],train_seconds=rec['train_seconds'],history=rec['history'])


def run(config, out, first):
    start=monotonic(); c=read(config); root=PROJECT/c['run']; ids=locked(c); torch.set_num_threads(2)
    require(sha(CACHE)==c['views']['exact']['sha256'] and sha(SUMMARY)==c['cohort']['summary_sha256'],'Score base changed')
    rows=torch.load(CACHE,weights_only=True,mmap=True,map_location='cpu')['rows']; by={(rows[i]['ancestor_id'],rows[i]['archive_role']):n for n,i in enumerate(ids)}
    pop=sorted({a for a,r in by}); require(len(by)==3*len(pop)==2988 and len(pop)==996,'Paired layout'); at=np.array([[by[a,r] for a in pop] for r in ROLES]); src=read(SUMMARY)
    seeds=c['seeds'][:1] if first else c['seeds']; draws=32 if first else c['bootstrap_draws']; rng=np.random.default_rng(c['cohort']['bootstrap_seed']);w=ws(len(pop),draws,rng);cw=ws(400,draws,rng);sw=ws(len(seeds),draws,rng)[1:].T
    matrix={}; values={}; arms=('i1d1','i0d1','i1d0','i0d0'); loc=np.arange(len(pop))
    for seed in seeds:
        matrix[str(seed)]={}
        for arm in arms:
            frozen=arm.startswith('i1'); base=PROJECT/src['run'] if frozen else root; stamp=base/'curves'/f'seed{seed}'/arm/'update918'; rec=src['matrix'][str(seed)][arm]['checkpoints']['918'] if frozen else read(stamp/'receipt.json'); f=stamp/'scores.npz';require(sha(f)==rec['scores_sha256'],'Scores digest changed')
            if not frozen:
                require(rec['config_sha256']==sha(config),'New receipt config differs')
                matrix[str(seed)][arm]=audit_arm(root,c,seed,arm,rec,read(stamp.parent/'complete.json'),stamp)
            else: matrix[str(seed)][arm]={k:rec[k] for k in ('scores_sha256','checkpoint_sha256','initial_sha256')}
            with np.load(f,allow_pickle=False) as obj:
                raw=obj['dev_indices']; cal=obj['calibration']; preds=obj['exact']; j=np.searchsorted(raw,ids)
                require(len(raw)==(3000 if frozen else 2988) and np.all(np.diff(raw)>0) and np.array_equal(raw[j],ids) and len(cal)==400 and np.isfinite(preds).all() and np.isfinite(cal).all(),'Global to local index mismatch');x=preds[j][at]
            vals={}
            for k,r in enumerate(ROLES[1:],1):vals[f'auc/{r}']=auc_rank(x[0],x[k],loc,loc,w)
            vals['auc/macro']=np.mean(list(vals.values()),axis=0)
            for alpha in (.05,.01):
                key=str(alpha); cut=float(np.sort(cal)[int(np.ceil((1-alpha)*400))-1]);require(rec['thresholds'][key]['threshold']==cut,'Frozen cut differs')
                recal=thresholds(cal,cw,alpha)
                for mode,cuts in [('frozen',np.full(len(w),cut)),('recal',recal)]:
                    metrics=[operating(row,w,cuts) for row in x]
                    for r,v in zip(ROLES,metrics):vals[f'{mode}/{key}/{r}']=v
                    vals[f'{mode}/{key}/macro']=np.mean(metrics[1:],axis=0)
                h=matched(x,w,alpha)
                for r,v in zip(ROLES[1:],h):vals[f'matched/{key}/{r}']=v
                vals[f'matched/{key}/macro']=np.mean(h,axis=0)
            values[seed,arm]=vals
        print(seed,'CPU checked',flush=True)
    metrics={}
    for metric in values[seeds[0],arms[0]]:
        z={a:np.stack([values[s,a][metric] for s in seeds]) for a in arms}; z['delta_D']=z['i1d1']-z['i0d1'];z['delta_C']=z['i1d0']-z['i0d0'];z['interaction']=z['delta_D']-z['delta_C']
        metrics[metric]={k:inference(v,sw) for k,v in z.items()}
    t=metrics['auc/macro']; decision=not first and all(t[k]['ci95'][0]>0 and min(t[k]['leave_one_out'])>0 for k in ('delta_D','interaction'))
    report(out,dict(analysis_seconds=monotonic()-start,first_only=first,config_sha256=sha(config),ancestors=len(pop),seeds=seeds,bootstrap_draws=draws,matrix=matrix,metrics=metrics,retain_discrete_integration=decision))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('out',type=Path);p.add_argument('--first',action='store_true');a=p.parse_args();run(a.config,a.out,a.first)
