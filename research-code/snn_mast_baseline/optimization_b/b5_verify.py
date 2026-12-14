"""Independent direct decision counts and paired bootstrap for decisive B5 measures."""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

from b3_data import report
from b5_data import context
from readout import read_json, require, sha
import numpy as np


def independent_panel(root, cfg, inputs, panel, cpu, channel):
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    seeds = cfg['seeds']
    m = len(seeds)
    for p in ('989', '993'):
        n = int(p)
        weights, cal_weight, sw = [rng.multinomial(k, [1/k]*k, size=cfg['bootstrap_draws'])
                                   for k in (n, cfg['calibration'], m)]
        if panel == p:
            break
    prior = Path(cfg['input_run'])
    dev = np.asarray(inputs['dev'])
    cal_ids = np.asarray(inputs['cal'])
    masks = {}
    replay = {}
    checked = 0
    max_error = 0.

    def check(actual, expected):
        nonlocal checked, max_error
        actual, expected = np.asarray(actual), np.asarray(expected)
        require(actual.shape == expected.shape, 'B5 independent recomputation shape')
        error = float(np.max(np.abs(actual-expected)))
        require(error <= 1e-12, f'B5 independent recomputation mismatch: {error}')
        max_error = max(max_error, error)
        checked += actual.size

    def quantify(vals):
        return np.quantile((sw.T * vals).sum(axis=0)/m, [.025,.975])

    def decision(pair, recalibrated):
        point, threshold, prediction = pair
        return prediction > threshold[:,None] if recalibrated else point

    for t, target in enumerate(('H','W')):
        role = cfg['target'][target]
        axis = inputs['layouts'][panel][inputs['layout_roles'].index(role)]
        pos = np.searchsorted(dev, axis)
        require(np.array_equal(dev[pos], axis), 'Independent target row join')
        for arm, seed in product(cfg['arms'], seeds):
            opposite = 'W' if target == 'H' else 'H'
            for direction in (target, opposite):
                name = f'{seed}-{direction}-{arm}-D'
                with np.load(prior/'models'/name/'scores.npz', allow_pickle=False) as data:
                    require(np.array_equal(data['dev_indices'], dev) and np.array_equal(data['cal_indices'], cal_ids),
                            'Independent original index binding')
                    original, calibration = data['original'][pos], data['calibration']
                order = np.argsort(-calibration)
                ndraw = cal_weight[:,order].cumsum(axis=1)
                for alpha, rank in cfg['strict_greater_ranks'].items():
                    cutoff = sorted(calibration, reverse=True)[rank-1]
                    cuts = calibration[order[(ndraw < rank).sum(axis=1)]]
                    found = original > cutoff
                    masks[target, arm, seed, direction, alpha] = (found, cuts, original)
                    with np.load(root/'models'/name/'scores.npz', allow_pickle=False) as data:
                        require(np.array_equal(data['dev_indices'],dev) and np.array_equal(data['cal_indices'],cal_ids),
                                'Independent hybrid index binding')
                        for view in ('00','10','01','11'):
                            preds = data[view+'_dev'][pos]
                            replay[target,arm,seed,direction,alpha,view] = (preds>cutoff, cuts, preds)
        opposite = 'W' if target == 'H' else 'H'
        for alpha, re in product(cfg['strict_greater_ranks'], (False,True)):
            mode = 'recalibrated' if re else 'fixed'
            counts, cross = {}, {}
            for arm in cfg['arms']:
                raw = [(masks[target,arm,s,target,alpha],masks[target,arm,s,opposite,alpha]) for s in seeds]
                losses = np.stack([seen[0]&~held[0] for seen,held in raw])
                repairs = np.stack([~seen[0]&held[0] for seen,held in raw])
                fixed_diffs = np.stack([seen[0].mean()-held[0].mean() for seen,held in raw])
                table = cpu[f'D/original/{alpha}/{mode}']
                expected = {key: table[f'{target}/{arm}/migration/{key}']
                            for key in ('first_only','second_only','net')}
                counted = [losses.mean(1).tolist(), repairs.mean(1).tolist(), fixed_diffs.tolist()]
                check(counted, [expected[k]['per_seed'] for k in ('first_only','second_only','net')])
                estimates = []
                for i,(seen,held) in enumerate(raw):
                    loss, repair = decision(seen,re)&~decision(held,re), ~decision(seen,re)&decision(held,re)
                    estimates.append(np.sum(weights*(loss.astype(np.int8)-repair),axis=1)/n)
                check(quantify(np.asarray(estimates)), expected['net']['ci95'])
                counts[arm] = [(seen,held) for seen,held in raw]
                cross[arm] = [held for seen,held in raw]
                matrix = []
                ensemble = []
                for seed in seeds:
                    points, draws = [], []
                    for v in ('00','10','01','11'):
                        s = replay[target,arm,seed,target,alpha,v]
                        h = replay[target,arm,seed,opposite,alpha,v]
                        points.append(s[0].mean()-h[0].mean())
                        draws.append(np.sum(weights*(decision(s,re).astype(np.int8)-decision(h,re)), axis=1)/n)
                    matrix.append(points)
                    ensemble.append(draws)
                coefficients = np.array([[ -.5,.5,-.5,.5],[-.5,-.5,.5,.5],[1,-1,-1,1],[0,1,-1,0]])
                contrasts = np.asarray(matrix) @ coefficients.T
                stacks = np.einsum('svb,kv->skb', ensemble, coefficients)
                for j, k in enumerate(('P','X','I','P_minus_X')):
                    result = channel[f'{alpha}/{mode}'][f'{target}/{arm}/fixed/net/{k}']
                    check(contrasts[:,j], result['per_seed'])
                    check(quantify(stacks[:,j]), result['ci95'])
            left,right = [counts[a] for a in cfg['arms']]
            def migration(pair):
                return decision(pair[0],re)&~decision(pair[1],re)
            denom = np.stack([np.sum(weights*migration(x),axis=1) for x in left])
            joint = np.stack([np.sum(weights*(migration(x)&migration(y)),axis=1) for x,y in zip(left,right,strict=True)])
            good = (sw.T*denom).sum(axis=0)
            result = cpu[f'D/original/{alpha}/{mode}'][f'{target}/loss_overlap/paired/second_given_first']
            ratio = (sw.T*joint).sum(axis=0)[good>0]/good[good>0]
            check(np.quantile(ratio,[.025,.975]), result['ci95'])
            if not re:
                check(sum(np.count_nonzero(migration(x)&migration(y)) for x,y in zip(left,right,strict=True))/
                      sum(np.count_nonzero(migration(x)) for x in left),result['point'])
            difference = [np.sum(weights*(decision(a,re).astype(np.int8)-decision(b,re)),axis=1)/n
                          for a,b in zip(*cross.values(),strict=True)]
            check(quantify(np.asarray(difference)),
                  cpu[f'D/original/{alpha}/{mode}'][f'{target}/cross_arm/net']['ci95'])
        masks.clear()
        replay.clear()
    return dict(numeric_checks=checked, max_abs_difference=max_error)


def main(root, destination=None, provenance=None):
    began = perf_counter()
    cfg,key = context(root)
    inputs = read_json(root/'inputs.json')
    cpu, paths = [read_json(root/f'{label}.json') for label in ('cpu','paths')]
    require(all(x['input_sha256'] == sha(root/'inputs.json') for x in (cpu, paths)), 'Independent inputs envelope')
    verified = {p: independent_panel(root,cfg,inputs,p,cpu['panels'][p],paths['panels'][p]) for p in ('989','993')}
    destination = root if destination is None else destination
    report(destination/'verified.json', dict(**key, panels=verified, cpu_sha256=sha(root/'cpu.json'),
          paths_sha256=sha(root/'paths.json'), seconds=perf_counter()-began, **(provenance or {})))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
