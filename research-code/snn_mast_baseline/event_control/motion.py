"""Exploratory within-motion comparison. Bins are fixed from original train reals only."""
import sys
import numpy as np
from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import MODELS, SEEDS, REAL, HELD, SOURCES, endpoint, load_refs, subsets, take
from rates import auc, cutoffs


def panel(score,labels,bins,cut):
    real=labels==REAL
    y=score>cut
    out={}
    for g in SOURCES:
        select=labels==g
        count=np.bincount(bins[select],minlength=10)
        hit=np.bincount(bins[select&y],minlength=10)
        rep=dict(n=count.tolist(),hits=hit.tolist(),total=int(count.sum()),predicted=int(hit.sum()))
        check(rep['total']>0 and (hit<=count).all(), 'invalid bin counts')
        if g!=REAL:
            within=[]
            for j,n in enumerate(count):
                a=score[real&(bins==j)]
                b=score[select&(bins==j)]
                check(len(a)>0,'no comparison real in occupied bin')
                within.append(auc(a,b) if n else None)
            rep.update(auc=auc(score[real],score[select]),matched=float(sum(
                n*q for n,q in zip(count,within) if n)/count.sum()),bins=within)
        out[g]=rep
    return out


def brief(report):
    return dict(auc=float(np.mean([report[g]['auc'] for g in HELD])),
                within=float(np.mean([report[g]['matched'] for g in HELD])),
                seen=report['pika']['auc'],seen_within=report['pika']['matched'],
                fp=report[REAL]['hits'],real_n=report[REAL]['n'],
                source={g:report[g]['matched'] for g in HELD})


def main(stage):
    free(ROOT)
    import torch
    torch.set_num_threads(2)
    version=snapshot()
    rows,data=load_material()
    sets=subsets(rows)
    check(stage in ('motionfirst','motionfull'),'stage')
    views=['clean'] if stage=='motionfirst' else ['clean','crf32']
    seeds=SEEDS[:2] if stage=='motionfirst' else SEEDS
    arms=MODELS[:6] if stage=='motionfirst' else MODELS
    refs,hashes=load_refs(rows,data,sets,views)
    motion={i:x['mean_motion'] for i,x in rows.items()}
    train=[motion[i] for i,x in rows.items() if x['label']==0 and x['split']=='train']
    check(len(train)==6000,'train contamination')
    edges=np.quantile(train,np.arange(1,10)/10)
    check(np.all(np.diff(edges)>0),'degenerate strata')
    models={k:{v:refs[v][k] for v in views} for k in ('statistics','semantic')}
    models['negative_motion']={'clean':{i:-x for i,x in motion.items()}}
    for seed in seeds:
        for arm in arms:
            x,_=endpoint(seed,arm,views,hashes,sets)
            models[f'{seed}/{arm}']=x
    out,table={},{}
    for k,x in models.items():
        cut=cutoffs(take(x['clean'],sets['calibration']))[0]
        for v,values in x.items():
            ids=sets[v]
            labels=np.array([name(rows[i]) for i in ids])
            bins=np.searchsorted(edges,take(motion,ids),side='left')
            z=panel(take(values,ids),labels,bins,cut)
            key=k+'/'+v
            out[key]=z
            table[key]=q=brief(z)
            print(key,*(round(q[f],5) for f in ['auc','within','seen','seen_within']),q['fp'])
    d=ROOT/'control'/stage
    d.mkdir(exist_ok=True)
    pin(d/'cells.json',out)
    pin(d/'summary.json',table)
    pin(d/'receipt.json',dict(verified=True,commit=version['commit'],edges=edges.tolist(),views=hashes,
         n_train_real=6000,cells=sha(d/'cells.json'),summary=sha(d/'summary.json'),seeds=seeds,arms=arms,
         rule='Exploratory after seed 17; original real training deciles; within-source fake count weighting'))


if __name__=='__main__':
    main(sys.argv[1])
