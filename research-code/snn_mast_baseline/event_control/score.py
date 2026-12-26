"""Rebuild paired development estimates using ancestor multiplicities, independent of C.

Reported units are proportions. There is one representative per ancestor, one
shared set of true negatives, and nine equally weighted unseen source groups.
No operating point is estimated on a transformed sample.
"""
import numpy as np

from material import ROOT, CONFIG, check, free, load_material, name, pin, read, sha, snapshot
from paired import HELD, REAL, SEEDS, MODELS, endpoint, load_refs, subsets, take

N = CONFIG['resamples']
RNG = 2026122503
VIEWS = ('clean', 'crf32')
POP = (REAL, *HELD)
COMPARISONS = {
    'TD-SD': {'TD':1,'SD':-1}, 'TC-SC': {'TC':1,'SC':-1},
    'TF-SF': {'TF':1,'SF':-1}, 'TD-OD': {'TD':1,'OD':-1},
    'TC-OC': {'TC':1,'OC':-1}, 'SD-OD': {'SD':1,'OD':-1},
    'SC-OC': {'SC':1,'OC':-1}, 'TD-TC': {'TD':1,'TC':-1},
    'SD-SC': {'SD':1,'SC':-1}, 'OD-OC': {'OD':1,'OC':-1},
    'TD-TF': {'TD':1,'TF':-1}, 'SD-SF': {'SD':1,'SF':-1},
    'TD-AN': {'TD':1,'AN':-1}, 'OD-AN': {'OD':1,'AN':-1},
    'I': {'TD':1,'SD':-1,'TC':-1,'SC':1},
    # Exploratory, specified only after viewing the first 24 models. Contrast
    # existing paired cells with the same draws. Not the planned T-vs-S I.
    'J': {'SD':1,'OD':-1,'SC':-1,'OC':1},
}


def multiplicities(rng, draws, n):
    # Flatten the draw index and element index into a single bin. A repeated
    # ancestor contributes exactly its multiplicity in every compared model.
    indices = rng.integers(n, size=(draws, n))
    indices += n*np.arange(draws)[:, None]
    counts = np.bincount(indices.ravel(), minlength=draws*n).reshape(draws,n)
    check(counts.max() < 256 and (counts.sum(axis=1)==n).all(), 'invalid ancestor multiplicity')
    return counts.astype(np.uint8)


def design(rows, sets, draws=N):
    rng = np.random.default_rng(RNG)
    groups, weights = {}, {}
    for g in POP:
        ids = sorted((i for i in sets['crf32'] if name(rows[i])==g), key=lambda i:rows[i]['ancestor_id'])
        check(len(ids)==len({rows[i]['ancestor_id'] for i in ids})>0, 'ancestor collision')
        groups[g] = ids
        weights[g] = multiplicities(rng,draws,len(ids))
    seeds = multiplicities(rng,draws,len(SEEDS))
    cal = [i for i in rows if rows[i]['split']=='calibration']
    check(sorted(cal)==sets['calibration'], 'calibration order')
    weights['cal'] = multiplicities(rng,draws,len(cal))
    return groups, weights, seeds, cal


def weighted_moments(x, w):
    # Reference each vector to a fixed offset to avoid cancellation.
    offset = x.mean()
    delta = x-offset
    first = (w@delta)/w.shape[1]
    second = (w@(delta*delta))/w.shape[1]
    return offset+first, np.sqrt(np.maximum(second-first*first, 1e-12))


def boundaries(a,b,w,fusion):
    """Convert each calibration into test: temporal + ratio * semantic > cut.

    Centers cancel in the comparison, while each resampled SD and the order
    statistic must change. Weighted order statistics avoid expanded rows.
    """
    check(w.shape[1]==len(a)==len(b) and len(b)==1000,'calibration sample count')
    if fusion:
        ratio = weighted_moments(b,w)[1] / weighted_moments(a,w)[1]
    else:
        ratio = np.zeros(len(w))
    cut = np.empty_like(ratio)
    for start in range(0,len(w),128):
        sl = slice(start,start+128)
        v = b[None,:] + ratio[sl,None]*a[None,:]
        rank = np.argsort(-v,axis=1)
        mass = np.take_along_axis(w[sl],rank,axis=1).cumsum(axis=1,dtype=np.uint16)
        idx = np.argmax(mass>=51,axis=1)
        r = np.arange(len(idx))
        cut[sl] = v[r,rank[r,idx]]
    check(np.isfinite(ratio).all() and np.isfinite(cut).all(), 'threshold computation')
    return ratio,cut


def weighted_hits(sem, temp, w, k, cut):
    fixed = temp + k[0]*sem > cut[0]
    result = np.empty((len(w)+1,2))
    result[0,:] = np.mean(fixed)
    result[1:,0] = np.sum(w[:,fixed],axis=1,dtype=np.int64)/len(sem)
    for start in range(0,len(w),96):
        sl = slice(start,min(start+96,len(w)))
        pos = slice(sl.start+1,sl.stop+1)
        v = temp[None,:]+k[pos,None]*sem[None,:]
        hits = v>cut[pos,None]
        result[pos,1] = np.sum(w[sl]*hits,axis=1,dtype=np.int64)/len(sem)
    return result


def summarize(z, seeds, groups):
    """[full + draws, frozen/recalibrated, seed, source] to paired reports."""
    check(z.shape==(1+len(seeds),2,len(SEEDS),len(groups)), 'contrast shape')
    point = z[0,0]
    reps = np.einsum('drsg,ds->drg',z[1:],seeds)/len(SEEDS)
    out = {}
    for metric, cols in [('fpr',slice(0,1)),('recall',slice(1,None))]:
        x = point[:,cols]
        mean = x.mean()
        interval = np.percentile(reps[:,:,cols].mean(axis=2),[2.5,97.5],axis=0)
        by_seed = x.mean(axis=1)
        row = dict(point=float(mean),frozen=interval[:,0].tolist(),recalibrated=interval[:,1].tolist(),
                   seed=by_seed.tolist(),without_seed=((x.sum()-x.sum(1))/((len(SEEDS)-1)*x.shape[1])).tolist())
        if metric=='recall':
            by_source=x.mean(0)
            row['source']=dict(zip(HELD,by_source.tolist()))
            row['without_source']=dict(zip(HELD,((by_source.sum()-by_source)/(len(HELD)-1)).tolist()))
            row['lowest_source_change']=HELD[int(by_source.argmin())]
        out[metric]=row
    return out


def compute(rows, sets, sem, models, draws=N):
    groups,w,seed_counts,cal = design(rows,sets,draws)
    cal_weights = np.vstack([np.ones((1,len(cal)),dtype=np.uint8),w['cal']])
    result = {}
    # One leading row carries the actual, unresampled point estimates.
    acal = take(sem['clean'],cal)
    for kind in ('raw','fusion'):
        values = {}
        for arm in models:
            x = np.empty((2,draws+1,2,len(SEEDS),len(groups)))
            for i,seed in enumerate(SEEDS):
                scores = models[arm][seed]
                bcal = take(scores['clean'],cal)
                ratio,cut = boundaries(acal,bcal,cal_weights,kind=='fusion')
                for j,v in enumerate(VIEWS):
                    for k,(g,ids) in enumerate(groups.items()):
                        x[j,:,:,i,k] = weighted_hits(take(sem[v],ids),take(scores[v],ids),w[g],ratio,cut)
            values[arm]=x
            print('rebuilt',kind,arm,flush=True)
        report = {}
        def add(key, arr):
            report[key] = {v:summarize(q,seed_counts,groups)
                           for v,q in zip((*VIEWS,'crf32_minus_clean'),(arr[0],arr[1],arr[1]-arr[0]))}
        for key,x in values.items():
            add(key,x)
        for key,formula in COMPARISONS.items():
            if set(formula) <= set(values):
                add(key,sum(values[arm]*value for arm,value in formula.items()))
        result[kind]=report
    return result


def main():
    import torch
    torch.set_num_threads(2)
    version = snapshot()
    rows, data = load_material()
    sets = subsets(rows)
    refs,hashes = load_refs(rows,data,sets,VIEWS)
    source = ROOT/'control/full'
    rec = read(source/'receipt.json')
    check(rec['checked'] and rec['n_models']==27 and all(rec['views'][k]==v for k,v in hashes.items())
          and sha(source/'means.json')==rec['files']['means'], 'full review required')
    primary = read(source/'means.json')
    models = {arm:{s:endpoint(s,arm,VIEWS,hashes,sets)[0] for s in SEEDS} for arm in MODELS}
    stats = compute(rows,sets,{v:refs[v]['semantic'] for v in VIEWS},models)
    checked = 0
    for kind,records in stats.items():
        for arm in MODELS:
            for v in VIEWS:
                q = primary['clean_crf32' if v=='clean' else v][arm][kind]
                for key in ('fpr','recall'):
                    t = records[arm][v][key]
                    check(abs(t['point']-q[key])<1e-12, 'point disagreement')
                    checked += 1
                for g in HELD:
                    check(abs(records[arm][v]['recall']['source'][g]-q['source'][g])<1e-12, 'source mismatch')
                    checked += 1
    dest = ROOT/'control/score'
    dest.mkdir(exist_ok=True)
    files = {}
    for name_,records in stats.items():
        free(ROOT)
        path=dest/(name_+'.json')
        pin(path,records)
        files[name_]=sha(path)
        print(name_,'I',records['I']['crf32_minus_clean']['recall']['point'])
    pin(dest/'receipt.json',dict(verified=True,commit=version['commit'],checked=checked,
                                 files=files,seeds=SEEDS,draws=N,rng=RNG,groups=POP,
                                 posthoc={'J':'(SD-OD)-(SC-OC); descriptive, not a promotion criterion'},
                                 paired_receipt=sha(source/'receipt.json')))
    print('verified',checked)


if __name__=='__main__':
    main()
