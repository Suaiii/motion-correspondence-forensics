"""Rebuild the A1 primary AUROC estimates using negative ranks, independent of analyze.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core import CACHE, ROOT, ROLES, read, require, role, sha


def auc_rank(negative, positive, ng, pg, weights):
    o=np.argsort(negative,kind='stable'); neg=negative[o]
    lo=np.searchsorted(neg,positive,side='left'); hi=np.searchsorted(neg,positive,side='right')
    output=[]
    for w in np.array_split(weights,max(1,(len(weights)+63)//64)):
        cum=np.pad(w[:,ng[o]].cumsum(axis=1,dtype=np.int64),((0,0),(1,0)))
        wp=w[:,pg]
        output.extend(((cum[:,lo]+cum[:,hi])*wp).sum(axis=1)/(2*cum[:,-1]*wp.sum(axis=1)))
    return np.asarray(output)


def run(config, summary_path):
    cfg=read(config); result=read(summary_path)
    seeds=cfg['seeds']; n=cfg['ancestors']; draws=cfg['bootstrap_draws']; salt=cfg['bootstrap_seed']
    require(result['seeds']==seeds and result['bootstrap_draws']==draws and sha(CACHE)==cfg['cache_sha256'] and
            result['config_sha256']==sha(config),'Wrong summary, config or input cache')
    rows=torch.load(CACHE,weights_only=True,map_location='cpu',mmap=True)['rows']
    ids=np.array([i for i,r in enumerate(rows) if r['split']==cfg['split']]); selected=[rows[i] for i in ids]
    groups=np.unique([r['ancestor_id'] for r in selected],return_inverse=True)[1]; roles=np.array([role(r) for r in selected])
    require(len(ids)==3*n and all(np.array_equal(np.sort(groups[roles==r]),np.arange(n)) for r in ROLES),'Invalid paired role layout')
    rng=np.random.default_rng(salt); w=np.vstack((np.ones(n,dtype=np.int16),rng.multinomial(n,np.full(n,1/n),draws).astype(np.int16)))
    rng.multinomial(400,np.full(400,1/400),draws)  # Keep registered sequence including independent calibration draws.
    sw=rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),draws)
    dest=ROOT/'mech_a'/cfg['run_id']; real=roles=='real'; fake=[roles==r for r in ROLES[1:]]; results={}
    for arm in cfg['arms']:
        examples=[]
        for seed in seeds:
            stamp=dest/f'seed{seed}'; f=stamp/'scores.npz'; receipt=result['files'][str(seed)]
            require(sha(f)==receipt['scores_sha256'] and sha(stamp/'ready.json')==receipt['ready_sha256'],'Artifact identity changed')
            with np.load(f,allow_pickle=False) as x:
                s=x[arm]; require(np.array_equal(ids,x['indices']) and s.shape==(4,4,len(ids)),'Replay rows or axes changed')
            def macro(z):
                return sum((auc_rank(z[real],z[p],groups[real],groups[p],w) for p in fake))/2
            examples.append(macro(s[0,0])-sum(map(macro,s[:,2]))/4)
        results[arm]=np.array(examples)
    snn,ann=cfg['arms']; results['SNN_minus_continuous']=results[snn]-results[ann]
    audited={}; errors=[]
    for arm,v in results.items():
        by_seed=v[:,0]; common=np.mean(v[:,1:],axis=0); joint=np.einsum('ij,ji->i',sw,v[:,1:])/len(seeds)
        loo=[float(np.delete(by_seed,i).mean()) for i in range(len(seeds))]
        a=dict(point=float(by_seed.mean()),ci95=np.quantile(joint,[.025,.975]).tolist(),fixed_seed_ci95=np.quantile(common,[.025,.975]).tolist(),by_seed=by_seed.tolist(),leave_one_out=loo)
        b=result['metrics']['auc/macro'][arm]['O_minus_H']
        errors.extend(float(np.max(np.abs(np.asarray(a[k])-b[k]))) for k in a)
        audited[arm]=a
    supports=all(audited[k]['ci95'][0]>0 and min(audited[k]['leave_one_out'])>0 for k in (snn,'SNN_minus_continuous'))
    require(max(errors)<=1e-12 and supports==result['suggest_integration_ablation'],'Independent primary audit disagrees')
    return dict(summary_sha256=sha(summary_path),pairs=len(seeds),ancestors=n,bootstrap_draws=draws,max_abs_discrepancy=max(errors),
                suggest_integration_ablation=supports,estimates=audited)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path);p.add_argument('summary',type=Path);a=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(a.config,a.summary),indent=2,allow_nan=False))
