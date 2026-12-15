"""Independent strict-threshold counts and paired interval recomputation for A-R2."""
from time import perf_counter

import numpy as np

from ar2_data import ARMS, RUN, SOURCES, VIEWS, admitted, cells, context
from ar2_replay import sealed
from core import read, report, require, sha


def counts(scores, cut, weights):
    return np.sum((scores[None,:] > np.asarray(cut).reshape(-1,1))*weights,axis=1)/scores.size


def feature_cut(calibration, resample, rank):
    # Reverse rank: rank 1 selects the first element of the descending expanded resample.
    ids = np.argsort(-calibration,kind='stable')
    weights = resample[:,ids]
    return calibration[ids[(weights.cumsum(axis=1)<rank).sum(axis=1)]]


def interpolated(scores, counts_by_item):
    """Find the bracketing descending cumulative count then count selected ties directly."""
    real = scores[0]
    order = np.argsort(-real,kind='stable')
    w = counts_by_item
    target = .05*len(real)
    threshold = real[order[(w[:,order].cumsum(axis=1)<target).sum(axis=1)]]
    real_strict = counts(real,threshold,w)*len(real)
    real_ties = (w*(real==threshold[:,None])).sum(axis=1)
    q = (target-real_strict)/real_ties
    require(np.all((q>=-1e-12)&(q<=1+1e-12)), 'Working point beyond the tie group')
    return np.stack([counts(x,threshold,w)+q*(w*(x==threshold[:,None])).sum(axis=1)/len(real) for x in scores])


def estimate(m, sw):
    point = m[:,0]
    draws = np.einsum("ds,sd->d",sw,m[:,1:])/len(point)
    return dict(point=point.mean(),ci95=np.quantile(draws,[.025,.975]),by_seed=point,
                leave_one_out=[np.delete(point,i).mean() for i in range(len(point))])


def rebuild(scores, calibration, w, cw, mode):
    if mode == 'equal5':
        return np.array([interpolated(view,w) for view in scores])
    rank = 21 if mode.endswith('0.05') else 5
    cut = feature_cut(calibration,cw,rank) if mode.startswith('recal') else np.sort(calibration)[-rank]
    return np.array([[counts(role,cut,w) for role in view] for view in scores])


def transfer(endpoint, view, arm, target):
    col = 1+SOURCES.index(target)
    other = SOURCES[1-SOURCES.index(target)]
    known = endpoint[target,arm][:,col]
    unfamiliar = endpoint[other,arm][:,col]
    return ((known[view]-unfamiliar[view])-(known[0]-unfamiliar[0]),
            unfamiliar[0]-unfamiliar[view])


def run():
    started = perf_counter()
    _, contract, key = context()
    manifest = admitted(key)
    reference = read(RUN/'results.json')
    require(all(reference[k]==key[k] for k in key) and reference['inputs_sha256']==sha(RUN/'inputs.json'),
            'Primary result identity')
    archived = {cell:sealed(cell,key,manifest)[:2] for cell in cells(contract)}
    seeds = contract['seeds']
    draws = contract['bootstrap_draws']
    rng = np.random.default_rng(contract['AR2']['bootstrap_seed'])
    result = {}
    for size in ('989','993'):
        layout = np.array(manifest['layout'][size])
        def sample(n):
            return np.r_[np.ones((1,n),dtype=np.int64),
                         rng.multinomial(n,[1/n]*n,size=draws)]
        w,cw,sw = (sample(n) for n in (int(size),400,len(seeds)))
        errors = []
        checked = 0
        for mode in ('fixed0.05','recal0.05','equal5','fixed0.01','recal0.01'):
            matrices = []
            for seed in seeds:
                endpoints = {(src,arm):rebuild(archived[seed,src,arm][0][:,layout],
                             archived[seed,src,arm][1],w,cw,mode) for src in SOURCES for arm in ARMS}
                terms = {}
                for vi,view in enumerate(VIEWS[1:],1):
                    for arm in ARMS:
                        groups = {t:transfer(endpoints,vi,arm,t) for t in SOURCES}
                        groups['macro'] = tuple((a+b)/2 for a,b in zip(*groups.values()))
                        for t, vals in groups.items():
                            terms.update({f'{mode}/{view}/{arm}/{t}/{name}':v
                                          for name,v in zip(('J','L_held'),vals)})
                        for src in SOURCES:
                            r = endpoints[src,arm]
                            terms[f'{mode}/{view}/{arm}/{src}/FPR_increase'] = r[vi,0]-r[0,0]
                terms.update({s.replace('/i1d1/','/snn_minus_continuous/'):v-terms[s.replace('/i1d1/','/i1d0/')]
                              for s,v in tuple(terms.items()) if '/i1d1/' in s})
                matrices.append(terms)
            for metric in matrices[0]:
                got = estimate(np.array([x[metric] for x in matrices]),sw[1:])
                want = reference['panels'][size]['interactions'][metric]
                errors.extend(float(np.max(np.abs(np.asarray(v)-want[k]))) for k,v in got.items())
                checked += 1
        require(max(errors)<1e-12, f'Independent discrepancy on {size}: {max(errors)}')
        result[size] = dict(metrics=checked, maximum_difference=max(errors))
    report(RUN/'independent.json',dict(**key,results_sha256=sha(RUN/'results.json'),
                                      panels=result,cpu_seconds=perf_counter()-started))


if __name__ == '__main__':
    run()
