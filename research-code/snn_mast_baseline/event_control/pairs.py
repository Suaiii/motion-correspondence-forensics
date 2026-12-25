"""Post-hoc paired ranking and decision differences, no inference or refitting."""
import numpy as np
from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import SEEDS, MODELS, HELD, REAL, SOURCES, take, endpoint, load_refs, subsets
from rates import cutoffs

VIEWS = ('clean','crf32')
PAIRS = [('TD','SD'),('TC','SC'),('TF','SF'),('TD','OD'),('SD','OD'),('TD','TC'),
         ('TD','TF'),('TD','AN'),('OD','OC'),('SD','SC'),('OD','AN'),('OD','statistics'),
         ('TD','statistics'),('TD','semantic'),('AN','statistics'),('TF','statistics'),
         ('TD','negative_motion'),('OD','negative_motion'),('AN','negative_motion'),
         ('statistics','negative_motion'),('semantic','negative_motion')]


def ranks(x):
    _,idx,n=np.unique(x,return_inverse=True,return_counts=True)
    rank=(n.cumsum()-(n-1)/2)[idx]
    rank-=rank.mean()
    length=np.linalg.norm(rank)
    check(length>0,'constant score')
    return rank/length


def compare(x,y,px,py,is_fake):
    left,right=px==is_fake,py==is_fake
    out=dict(n=len(px),both=int(np.sum(left&right)),missed=int(np.sum(~left&~right)),
             left_only=int(np.sum(left&~right)),right_only=int(np.sum(~left&right)),
             disagreement=float(np.mean(px!=py)),spearman=float(ranks(x)@ranks(y)))
    check(out['both']+out['missed']+out['left_only']+out['right_only']==len(px) and
          out['left_only']-out['right_only']==int(np.sum(left))-int(np.sum(right)), 'accounting')
    return out


def main():
    import torch
    free(ROOT)
    torch.set_num_threads(2)
    version=snapshot()
    rows,data=load_material()
    sets=subsets(rows)
    refs,hashes=load_refs(rows,data,sets,VIEWS)
    ids=sets['crf32']
    labels=np.asarray([name(rows[i]) for i in ids])
    slices={g:labels==g for g in SOURCES}
    slices['nine']=np.isin(labels,HELD)
    scores={k:{v:refs[v][k] for v in VIEWS} for k in ('statistics','semantic')}
    scores['negative_motion']={'clean':{i:-q['mean_motion'] for i,q in rows.items()}}
    out={}
    for seed in SEEDS:
        for arm in MODELS:
            scores[arm]=endpoint(seed,arm,VIEWS,hashes,sets)[0]
        cuts={k:cutoffs(take(q['clean'],sets['calibration']))[0] for k,q in scores.items()}
        for view in VIEWS:
            q={k:take(d[view],ids) for k,d in scores.items() if view in d}
            for left,right in PAIRS:
                if right not in q:
                    continue
                x,y=q[left],q[right]
                px,py=x>cuts[left],y>cuts[right]
                out[f'{seed}/{view}/{left}-{right}']={
                    g:compare(x[mask],y[mask],px[mask],py[mask],g!=REAL) for g,mask in slices.items()}
    stats={}
    for v in VIEWS:
        for a,b in PAIRS:
            key=v+'/'+a+'-'+b
            if f'{SEEDS[0]}/{key}' not in out:
                continue
            ms=[out[f'{s}/{key}'] for s in SEEDS]
            stats[key]={}
            for name_,groups in [('real',[REAL]),('pooled',['nine']),('macro',HELD)]:
                vals=[m[g] for m in ms for g in groups]
                rec={field:float(np.mean([z[field] for z in vals])) for field in ('disagreement','spearman')}
                for field in ('both','missed','left_only','right_only'):
                    rec[field+'_rate']=float(np.mean([z[field]/z['n'] for z in vals]))
                    if len(groups)==1:
                        rec[field]=[z[field] for z in vals]
                stats[key][name_]=rec
    d=ROOT/'control/pairs'
    d.mkdir(exist_ok=True)
    pin(d/'cells.json',out)
    pin(d/'summary.json',stats)
    pin(d/'receipt.json',dict(verified=True,commit=version['commit'],views=hashes,
        cells=sha(d/'cells.json'),summary=sha(d/'summary.json'),n_pairs=len(out),
        convention='paired clean/CRF, within-source average ranks, left_only means correct only on left',
        seeds=SEEDS))
    for k,x in stats.items():
        print(k,*(round(x[g][field],4) for g in ('macro','real') for field in ('spearman','disagreement')))


if __name__=='__main__':
    main()
