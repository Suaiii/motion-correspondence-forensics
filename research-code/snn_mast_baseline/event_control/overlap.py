"""Post-hoc: distinguish the same detections from replacement at equal FPR.

No tuning. Frozen operating points are taken from the original calibration set.
For each view, compare with the existing equal-FPR diagnostic on development
negatives. At ties, one shared uniform draw per video defines expected overlap;
the number of fractional positive decisions is recorded separately.
"""
import numpy as np

from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import HEADS, HELD, REAL, SEEDS, MODELS, endpoint, subsets, load_refs, take
from rates import cutoffs


VIEWS = ('clean', 'crf32')


def equal(scores, real):
    r = scores[real]
    check(len(r) == 2000, 'real denominator')
    threshold = np.sort(r)[-100]
    fraction = (100 - np.sum(r > threshold)) / np.sum(r == threshold)
    weight = (scores > threshold) + fraction * (scores == threshold)
    check(abs(weight[real].sum()-100) < 1e-10, 'equal diagnostic')
    return weight


def flow(a, b, x, y):
    """a/b: original/CRF with frozen threshold; x/y: both at 5% FPR."""
    lost = a * (1.-b)
    d = dict(clean=a.mean(), crf32=b.mean(), equal_clean=x.mean(), equal_crf32=y.mean(),
             frozen_lost=lost.mean(), frozen_gained=((1.-a)*b).mean(),
             restored_lost=(lost*y).mean(), extra_from_old_misses=((1.-a)*(1.-b)*y).mean(),
             removed_from_crf_hits=(b*(1.-y)).mean(),
             equal_same=np.minimum(x,y).mean(), equal_lost=np.maximum(x-y,0.).mean(),
             equal_gained=np.maximum(y-x,0.).mean())
    check(abs(d['clean'] - d['frozen_lost'] + d['frozen_gained'] - d['crf32']) < 1e-12,
          'fixed transition')
    check(abs(d['crf32']+d['restored_lost']+d['extra_from_old_misses']-
              d['removed_from_crf_hits']-d['equal_crf32']) < 1e-12, 'restored transition')
    check(abs(d['equal_same']+d['equal_lost']-d['equal_clean']) < 1e-12 and
          abs(d['equal_same']+d['equal_gained']-d['equal_crf32']) < 1e-12, 'equal transition')
    return {k:float(v) for k,v in d.items()}


def mean_over(runs):
    return {k:float(np.mean([r[k] for r in runs])) for k in runs[0]}


def one(obs, ids, labels, cal, targets):
    cutoff = cutoffs(take(obs['clean'],cal))[0]
    original, crf = [take(obs[v],ids) for v in VIEWS]
    real = labels==REAL
    a,b = [(v>cutoff).astype(float) for v in (original,crf)]
    x,y = [equal(v,real) for v in (original,crf)]
    results = {}
    for g in (*HELD, REAL):
        i = labels==g
        item = flow(a[i],b[i],x[i],y[i])
        for j,(fixed,diagnostic) in enumerate((('clean','equal_clean'), ('crf32','equal_crf32'))):
            target = targets[j]['source'][g]
            check(i.sum()==target['n'] and abs(item[fixed]-target['rate'])<1e-12, 'frozen scores')
            expected = .05 if g==REAL else target['equal']
            check(abs(item[diagnostic]-expected)<1e-12, 'equal scores')
        results[g] = item
    ix = np.isin(labels,HELD)
    fractional = [int(((z>0)&(z<1)&(ix|real)).sum()) for z in (x,y)]
    return dict(by_group=results,held=mean_over([results[g] for g in HELD]),
                real=results[REAL],fractional=fractional)


def main():
    import torch
    torch.set_num_threads(2)
    free(ROOT)
    review = ROOT/'control/full'
    receipt = read(review/'receipt.json')
    check(receipt['n_models']==27 and receipt['checked'] and all(
        sha(review/(f+'.json')) == receipt['files'][f] for f in ('cells','references')),
        'full report integrity')
    cells = read(review/'cells.json')
    ref_cells = read(review/'references.json')
    rows,data = load_material()
    sets = subsets(rows)
    ids = sets['crf32']
    labels = np.array([name(rows[i]) for i in ids])
    check(np.isin(labels,HELD).sum()==6876, 'unseen denominator')
    refs,hashes = load_refs(rows,data,sets,VIEWS)
    check(all(hashes[v]==receipt['views'][v] for v in VIEWS), 'panel hashes')
    panels = ['clean_crf32','crf32']
    records, summary = {}, {}
    for arm in (*HEADS, *MODELS):
        samples = []
        for seed in ([None] if arm in HEADS else SEEDS):
            if seed is None:
                key = arm
                scores = {v:refs[v][arm] for v in VIEWS}
                targets = [ref_cells[p][arm] for p in panels]
            else:
                key = f'{seed}/{arm}'
                scores = endpoint(seed,arm,VIEWS,hashes,sets)[0]
                targets = [cells[key][p]['raw'] for p in panels]
            records[key] = one(scores,ids,labels,sets['calibration'],targets)
            samples.append(records[key])
        summary[arm] = {pop:mean_over([run[pop] for run in samples]) for pop in ('held','real')}
    out = ROOT/'control/overlap'
    out.mkdir(exist_ok=True)
    pin(out/'cells.json',records)
    pin(out/'summary.json',summary)
    pin(out/'receipt.json',dict(verified=True,commit=snapshot()['commit'],
        parent=sha(review/'receipt.json'), views=hashes, models=len(records),
        fractional=[sum(q['fractional'][i] for q in records.values()) for i in (0,1)],
        cells=sha(out/'cells.json'), summary=sha(out/'summary.json'),
        rule='After observing fixed and equal metrics. Equal uses real development scores; not a new threshold. '
             'Positive is detection on held, false positive on real. Averages over full denominators.'))
    print('matched frozen and equal decisions by ID',len(records))


if __name__ == '__main__':
    main()
