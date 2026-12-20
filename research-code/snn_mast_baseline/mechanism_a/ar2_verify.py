"""Independent strict-threshold counts and paired interval recomputation for A-R2."""
from time import perf_counter

import numpy as np

from ar2_data import ARMS, ROLES, RUN, SOURCES, VIEWS, admitted, cells, context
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


def absolute_endpoint(scores, calibration, weights, calibration_weights):
    """Recount absolute work points and four-way transitions from sealed logits."""
    from audit_primary import auc_rank

    count = weights.shape[1]
    groups = np.arange(count)
    output = {}

    def strict_rate(values, cutoffs):
        cutoffs = np.asarray(cutoffs).reshape(-1, 1)
        flags = values[None, :] > cutoffs
        return np.einsum('di,di->d', flags, weights) / values.size

    for view_index, view in enumerate(VIEWS):
        logits = scores[view_index]
        for role_index, role in enumerate(ROLES[1:], 1):
            output[f'auroc/{view}/{role}'] = auc_rank(
                logits[0], logits[role_index], groups, groups, weights)

        matched = interpolated(logits, weights)
        for role_index, role in enumerate(ROLES):
            output[f'equal5/{view}/{role}'] = matched[role_index]

        if view_index == 0:
            continue

        for alpha, rank in (('0.05', 21), ('0.01', 5)):
            fixed = np.repeat(np.sort(calibration)[-rank], len(weights))
            recalibrated = feature_cut(calibration, calibration_weights, rank)
            for mode, cutoffs in ((f'fixed{alpha}', fixed), (f'recal{alpha}', recalibrated)):
                rates = []
                for role_index, role in enumerate(ROLES):
                    rate = strict_rate(logits[role_index], cutoffs)
                    rates.append(rate)
                    output[f'{mode}/{view}/{role}'] = rate

                    clean_correct = (
                        (scores[0, role_index][None, :] > cutoffs) == (role_index > 0))
                    changed_correct = (
                        (logits[role_index][None, :] > cutoffs) == (role_index > 0))
                    categories = {
                        'new_error': clean_correct & ~changed_correct,
                        'corrected': ~clean_correct & changed_correct,
                        'persistent_error': ~clean_correct & ~changed_correct,
                        'persistent_correct': clean_correct & changed_correct,
                    }
                    transition = {
                        name: np.einsum('di,di->d', flags, weights) / count
                        for name, flags in categories.items()
                    }
                    eligible = transition['new_error'] + transition['persistent_correct']
                    transition['clean_hits'] = eligible
                    transition['loss_given_clean_hit'] = np.divide(
                        transition['new_error'], eligible, out=np.full(len(eligible), np.nan),
                        where=eligible > 0)
                    require(np.allclose(sum(transition[name] for name in categories), 1,
                                        rtol=0, atol=1e-12),
                            'Independent transition classes do not partition the panel')
                    for name, values in transition.items():
                        output[f'{mode}/{view}/{role}/{name}'] = values

    return output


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
        absolute_values = {}

        for seed in seeds:
            for source in SOURCES:
                for arm in ARMS:
                    scores, calibration = archived[seed, source, arm]
                    metrics = absolute_endpoint(scores[:, layout], calibration, w, cw)
                    for name, values in metrics.items():
                        absolute_values.setdefault(f'{source}/{arm}/{name}', []).append(values)

        absolute_errors = []
        for name, seed_values in absolute_values.items():
            calculated = estimate(np.stack(seed_values), sw[1:])
            expected = reference['panels'][size]['absolute'][name]
            require(expected['undefined_draws'] == 0,
                    f'Primary absolute metric has undefined bootstrap draws: {name}')
            for statistic, values in calculated.items():
                measured = np.asarray(values, dtype=float)
                target = np.asarray(expected[statistic], dtype=float)
                require(np.isfinite(measured).all() and np.isfinite(target).all(),
                        f'Nonfinite absolute audit value: {name}, {statistic}')
                difference = np.abs(measured - target)
                absolute_errors.append(float(np.nanmax(difference)))
        require(set(absolute_values) == set(reference['panels'][size]['absolute']),
                f'Independent absolute metric coverage on {size}')
        require(max(absolute_errors) < 1e-12,
                f'Independent absolute discrepancy on {size}: {max(absolute_errors)}')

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
        result[size] = dict(metrics=checked, maximum_difference=max(errors),
                            absolute_metrics=len(absolute_values),
                            absolute_maximum_difference=max(absolute_errors))
    report(RUN/'independent.json',dict(**key,results_sha256=sha(RUN/'results.json'),
                                      panels=result,cpu_seconds=perf_counter()-started))


if __name__ == '__main__':
    run()
