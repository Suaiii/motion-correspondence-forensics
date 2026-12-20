"""Recompute all A3 primary contrasts from score seals using pooled positive ranks."""
import argparse
import csv
import io
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from a3_cohort import locked
from core import CACHE, PROJECT, ROLES, SUMMARY, atomic, read, report, require, sha

ARMS = ('i1d1', 'i0d1', 'i1d0', 'i0d0')


def macro_auc(logits, weights):
    """Count twice the favorable pairs, with one credit for ties."""
    n = logits.shape[1]
    labels = np.repeat((0, 1, 1), n)
    flat = logits.ravel()
    order = np.argsort(flat, kind='stable')
    labels = labels[order]
    slots = order % n
    start = np.r_[0, np.flatnonzero(np.diff(flat[order])) + 1]
    parts = []
    for w in np.array_split(weights, (len(weights)+63)//64):
        stacked = w[:, slots]
        neg = np.add.reduceat(stacked * (labels == 0), start, axis=1, dtype=np.int64)
        pos = np.add.reduceat(stacked * (labels == 1), start, axis=1, dtype=np.int64)
        parts.append(((2 * neg.cumsum(1) - neg) * pos).sum(1) / (4*n*n))
    return np.concatenate(parts)


def verify(config, summary, first):
    started = monotonic()
    c, s = read(config), read(summary)
    seeds = c['seeds'][:1] if first else c['seeds']
    draws = 32 if first else 4000
    require(s['seeds']==seeds and s['bootstrap_draws']==draws and s['first_only'] is first
            and s['config_sha256']==sha(config) and s['ancestors']==996, 'Summary identity')
    ids = locked(c)
    require(sha(CACHE)==c['views']['exact']['sha256'] and sha(SUMMARY)==c['cohort']['summary_sha256'], 'Frozen data identity')
    cache = torch.load(CACHE, map_location='cpu', weights_only=True, mmap=True)
    rows = cache['rows']
    keys = {(rows[i]['ancestor_id'],rows[i]['archive_role']):int(i) for i in ids}
    groups = sorted({a for a,_ in keys})
    require(len(groups)==996 and len(keys)==3*len(groups), 'Ancestor triplets')
    globals_ = [[keys[a,r] for a in groups] for r in ROLES]
    root = PROJECT/c['run']; frozen = read(SUMMARY); old_root = PROJECT/frozen['run']
    rng=np.random.default_rng(c['cohort']['bootstrap_seed']); n = len(groups)
    weights=np.vstack([np.ones(n, dtype=np.int64),rng.multinomial(n,np.full(n,1/n),draws)])
    rng.multinomial(400,np.full(400,1/400),draws)
    seed_weights=rng.multinomial(len(seeds),np.full(len(seeds),1/len(seeds)),draws)
    decoded = {}; check_delta = []
    for seed in seeds:
        for arm in ARMS:
            old = arm.startswith('i1')
            base = (old_root if old else root)/'curves'/f'seed{seed}'/arm/'update918'
            rec=read(base/'receipt.json'); entry=s['matrix'][str(seed)][arm]
            require(rec['update']==918 and rec['seed']==seed and rec['arm']==arm,'Receipt identity')
            require(sha(base/'scores.npz')==rec['scores_sha256']==entry['scores_sha256'],'Scores seal')
            if old:
                original=frozen['matrix'][str(seed)][arm]['checkpoints']['918']
                require(rec['scores_sha256']==original['scores_sha256'],'Original score hash changed')
            else:
                require(sha(base/'receipt.json')==entry['receipt_sha256'] and rec['tau_inactive'] and
                        rec['initial_sha256']==frozen['matrix'][str(seed)]['i1'+arm[2:]]['checkpoints']['918']['initial_sha256'], 'New seal or initialization')
            with np.load(base/'scores.npz',allow_pickle=False) as f:
                raw,pred,cal=f['dev_indices'],f['exact'],f['calibration']
                look={int(k):v for k,v in zip(raw,pred,strict=True)}
                require(len(look)==len(raw)==(3000 if old else 2988) and len(cal)==400 and np.isfinite(pred).all() and np.isfinite(cal).all(),'Frozen row counts or values')
            scores=np.array([[look[i] for i in g] for g in globals_]); decoded[seed,arm]=macro_auc(scores,weights)
            for key, rank in (('0.05',21),('0.01',5)):
                cut=sorted(cal)[-rank]; require(rec['thresholds'][key]['threshold']==cut,'Original threshold rank')
                rates=(scores>cut).mean(1); vals=dict(zip(ROLES,rates)); vals['macro']=rates[1:].mean()
                for r,v in vals.items():check_delta.append(abs(float(v)-s['metrics'][f'frozen/{key}/{r}'][arm]['by_seed'][seeds.index(seed)]))
    d={a:np.stack([decoded[seed,a] for seed in seeds]) for a in ARMS};d['delta_D']=d['i1d1']-d['i0d1']; d['delta_C']=d['i1d0']-d['i0d0']; d['interaction']=d['delta_D']-d['delta_C']
    checks={}
    for key,v in d.items():
        points=v[:,0]; fixed=v[:,1:].mean(0); full=np.einsum('ds,sd->d',seed_weights,v[:,1:])/len(seeds)
        loo=[np.delete(points,i).mean() for i in range(len(seeds))] if not first else []
        a=dict(point=float(points.mean()),by_seed=points.tolist(),ci95=np.quantile(full,[.025,.975]).tolist(),fixed_seed_ci95=np.quantile(fixed,[.025,.975]).tolist(),leave_one_out=list(map(float,loo)))
        for k,v0 in a.items():
            check_delta.extend(np.abs(np.asarray(v0)-s['metrics']['auc/macro'][key][k]).ravel().tolist())
        checks[key]=a
    decision=not first and all(checks[k]['ci95'][0]>0 and min(checks[k]['leave_one_out'])>0 for k in ('delta_D','interaction'))
    require(max(check_delta)<1e-12 and decision==s['retain_discrete_integration'],'A3 cross-check differs')
    return dict(summary_sha256=sha(summary),first_only=first,seeds=seeds,draws=draws,ancestors=n,max_numeric_difference=max(check_delta),retain_discrete_integration=decision,primary=checks,cpu_seconds=monotonic()-started)


def by_seed(summary,out):
    s=read(summary); buffer=io.StringIO(); c=csv.writer(buffer,lineterminator='\n');c.writerow(('metric','component','seed','estimate','leave_one_seed_out'))
    for metric,row in s['metrics'].items():
        for term,v in row.items():
            require(len(s['seeds'])==len(v['by_seed'])==len(v['leave_one_out']),'Wrong per-seed dimensions')
            c.writerows((metric,term,seed,p,l) for seed,p,l in zip(s['seeds'],v['by_seed'],v['leave_one_out'],strict=True))
    atomic(out,lambda f:f.write(buffer.getvalue().encode()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('summary',type=Path);p.add_argument('audit',type=Path);p.add_argument('--csv',type=Path);p.add_argument('--first',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    result=verify(a.config,a.summary,a.first)
    if a.csv: by_seed(a.summary,a.csv)
    report(a.audit,result)
