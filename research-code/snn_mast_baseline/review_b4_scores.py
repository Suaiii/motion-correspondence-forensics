"""Independent CPU statistics for the frozen B4 endpoints, after file checks."""
import csv
import json

import numpy as np
from review_b4_control import B, CELLS, CROSS, EXPORT, TARGET, context, load, sha


def per_cell(scores, calibration, alternate):
    """Metrics per seed, then pair under the row order in the frozen panel."""
    metrics, changes = {}, {}
    for prefix, rank in [('0.05',21), ('0.01',5)]:
        cutoff = np.sort(calibration)[-rank]
        for j, role in enumerate(('real','hunyuan','wan')):
            p = scores[:,j].astype(float)
            q = alternate[:,j].astype(float)
            hit = p > cutoff
            for mode in ('fixed','recalibrated'):
                metrics[f'{prefix}|{mode}|{role}'] = hit.mean()
            old, new = hit == bool(j), (q > cutoff) == bool(j)
            for key, z in [('new_errors',old & ~new),('corrections',~old & new),
                           ('logit_shift',q-p),('absolute_logit_shift',np.abs(q-p))]:
                changes[f'{prefix}|{key}|{role}'] = z.mean()
    u = np.sort(scores[:,0])
    quota = len(u) / 20
    t = u[-int(np.ceil(quota))]
    prop = (quota - (u > t).sum()) / (u == t).sum()
    for i, role in [(1,'hunyuan'),(2,'wan')]:
        v = scores[:,i]
        ranks = np.searchsorted(u, v, side='left') + np.searchsorted(u, v, side='right')
        metrics['0.05|auroc|'+role] = ranks.mean() / (2*len(u))
        metrics['0.05|matched|'+role] = ((v>t).sum()+prop*(v==t).sum())/len(v)
    return metrics, changes


def rebuild(cfg, receipt, cal, dev, layouts):
    raw = {}
    for cell in CELLS:
        for seed in cfg['seeds']:
            name = '-'.join((str(seed), *cell))
            directory = B / 'models' / name
            meta = receipt['models'][name]
            assert sha(directory/'scores.npz') == meta['scores_sha256']
            with np.load(directory/'scores.npz', allow_pickle=False) as z:
                assert np.array_equal(z['cal_indices'],cal) and np.array_equal(z['dev_indices'],dev)
                assert np.array_equal(np.sort(z['calibration'])[[-21,-5]],meta['cutoffs'])
                assert all(np.isfinite(z[key]).all() for key in ['original','short320','calibration'])
                raw[cell,seed] = z['calibration'], z['original'], z['short320']
    for panel, groups in layouts.items():
        scope = {}
        index = np.searchsorted(dev, groups)
        assert np.array_equal(dev[index],groups)
        for cell in CELLS:
            for seed in cfg['seeds']:
                q, original, short = raw[cell,seed]
                scope[cell,seed] = q, original[index], short[index]
        yield panel, scope


def compute_cells(cfg, scope):
    store = {}
    def put(kind, spec, metrics, seed):
        for key, value in metrics.items():
            store.setdefault((kind,'|'.join(spec),key),{})[seed] = value

    for cell in CELLS:
        for seed in cfg['seeds']:
            q, x, y = scope[cell,seed]
            orig, changes = per_cell(x,q,y)
            alt, _ = per_cell(y,q,x)
            put('cells', (*cell,'original'), orig, seed)
            put('cells', (*cell,'short320'), alt, seed)
            put('switches', cell, changes, seed)
    return {key: np.array([values[seed] for seed in cfg['seeds']]) for key,values in store.items()}


def difference(cells, spec, metric):
    """Generate each exported contrast as linear weights over independent cell means."""
    name, *parts = spec.split('|')
    def read(direction, arm, regime, view, key=metric):
        if view is None:
            return cells['switches', '|'.join([direction,arm,regime]),key]
        return cells['cells', '|'.join([direction,arm,regime,view]),key]

    if name == 'migration_loss':
        target, arm, mode, view = parts
        assert metric.endswith('|'+TARGET[target])
        return read(target,arm,mode,view) - read('H' if target=='W' else 'W',arm,mode,view)
    group = parts[0]
    arms = ['i1d1','i1d0'] if name in ('SNN_minus_continuous','augmentation_interaction') else [parts[1]]
    regimes = ['M','D'] if name in ('M_minus_D','M_minus_D_flip','augmentation_interaction') else [parts[1]]
    view = None if name == 'M_minus_D_flip' else parts[-1]
    effects = []
    for d in ('HW' if group in ('cross','seen') else [group]):
        key = metric
        if group in ('cross','seen'):
            key += '|' + (CROSS if group == 'cross' else TARGET)[d]
        effects.append(sum((-1)**(u+v) * read(d,arm,mode,view,key)
                           for u,arm in enumerate(arms) for v,mode in enumerate(regimes)))
    return np.mean(effects,axis=0)


def check_table(panel, cfg, scope, result, receipt):
    cells = compute_cells(cfg, scope)
    table = result['results'][panel]
    exported = {}
    with (EXPORT / f'B4_{panel}_PER_SEED.csv').open() as stream:
        for row in csv.DictReader(stream):
            k = row['family'],row['condition'],row['metric'],int(row['seed'])
            assert k not in exported
            exported[k] = float(row['value'])
    maximum, count = 0., 0
    for fam, conditions in table.items():
        for spec, values in conditions.items():
            for key, v in values.items():
                scores = difference(cells,spec,key) if fam=='contrasts' else cells[fam,spec,key]
                drop = np.array([np.delete(scores,i).mean() for i in range(len(scores))])
                reported = receipt['aggregates'][panel][fam][spec][key]
                refs = [exported.pop((fam,spec,key,seed)) for seed in cfg['seeds']]
                maximum = max(maximum, abs(scores.mean()-v['point']), abs(scores.mean()-reported['point']),
                              abs(scores-refs).max(), abs(scores-v['per_seed']).max(),
                              abs(drop-v['leave_one_seed_out']).max(),
                              abs(np.array([drop.min(),drop.max()])-reported['leave_one_seed_out_range']).max())
                count += len(scores)
    assert not exported and count == 14616 and maximum < 1e-11, (len(exported),count,maximum)
    return dict(values=count, max_error=float(maximum)), cells


def interval_check(cfg, scope, n, rng, table):
    """Use ranked cutoff indices to rebuild the original-view paired bootstrap."""
    draws, seeds = cfg['bootstrap_draws'], cfg['seeds']
    cases, cal, runs = [rng.multinomial(k, np.ones(k)/k, size=draws)
                        for k in [n, 400, len(seeds)]]
    run_w = runs / len(seeds)
    data = {}
    for cell in CELLS:
        fixed = []
        varied = []
        for seed in seeds:
            c, x, _ = scope[cell,seed]
            # Sorted in ascending order: the 380th of 400 is the 21st largest.
            order = np.argsort(c)
            thresholds = c[order[np.argmax(cal[:,order].cumsum(axis=1) >= 380, axis=1)]]
            fixed.append((x > c[order[379]]).astype(np.int16))
            idx = 2 if cell[0] == 'H' else 1
            score_order = np.argsort(x[:,idx])
            counts_before = np.searchsorted(x[score_order,idx],thresholds,side='right')
            cumulative = np.cumsum(cases[:,score_order],axis=1,dtype=np.int16)
            hits = n - np.where(counts_before>0,cumulative[np.arange(draws),counts_before-1],0)
            varied.append(hits)
        block = np.stack(fixed, axis=1).reshape(n,-1)
        values = (cases.astype(float) @ block).reshape(draws,len(seeds),3)
        data[cell] = np.column_stack([np.einsum('dr,drc->dc',run_w,values),
                                      (np.stack(varied,axis=1)*run_w).sum(axis=1)]) / n
    checked = {}
    def check(name, metric, values):
        ci = np.quantile(values,[.025,.975])
        expected = table[name][metric]['ci95']
        assert np.allclose(ci, expected, rtol=0, atol=1e-11), (name,metric,ci,expected)
        checked[name+'/'+metric] = ci.tolist()

    gains = {}
    for arm in ('i1d1','i1d0'):
        gain, seen, recal, advantage = [], [], [], []
        for d, other, target, held in [('H','W',1,2),('W','H',2,1)]:
            org = data[d,arm,'D']
            migrated = data[other,arm,'D']
            diff = data[d,arm,'M'] - org
            gain.append(diff[:,held])
            seen.append(diff[:,target])
            recal.append(diff[:,3])
            check(f'migration_loss|{d}|{arm}|D|original','0.05|fixed|'+TARGET[d],
                  org[:,target]-migrated[:,target])
            check(f'M_minus_D|{d}|{arm}|original','0.05|fixed|real',diff[:,0])
            check(f'M_minus_D|{d}|{arm}|original','0.05|fixed|'+CROSS[d],diff[:,held])
            advantage.append(org[:,held])
        gains[arm] = np.mean(gain,axis=0)
        gains[arm+'D'] = np.mean(advantage,axis=0)
        check(f'M_minus_D|cross|{arm}|original','0.05|fixed',gains[arm])
        check(f'M_minus_D|seen|{arm}|original','0.05|fixed',np.mean(seen,axis=0))
        check(f'M_minus_D|cross|{arm}|original','0.05|recalibrated',np.mean(recal,axis=0))
    check('augmentation_interaction|cross|original','0.05|fixed',gains['i1d1']-gains['i1d0'])
    check('SNN_minus_continuous|cross|D|original','0.05|fixed',gains['i1d1D']-gains['i1d0D'])
    return checked


def audit_scores():
    cfg, receipt, _, cal, dev, layouts = context()
    result = load(B/'result.json',receipt['cloud_sha256']['result.json'])
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    summary = {}
    for panel, scope in rebuild(cfg,receipt,cal,dev,layouts):
        table = result['results'][panel]['contrasts']
        details, cells = check_table(panel,cfg,scope,result,receipt)
        limits = interval_check(cfg,scope,int(panel),rng,table)
        def metric(spec, mode='fixed'):
            values = difference(cells,spec,'0.05|'+mode)
            return dict(point=float(values.mean()),positive=int((values>0).sum()),
                        loo_min=float((values.sum()-values.max())/13),loo_max=float((values.sum()-values.min())/13))
        detail = {}
        for d in ('H','W'):
            z = {}
            for mode in ('fixed','matched','auroc'):
                vals = difference(cells,'migration_loss|'+d+'|i1d1|D|original','0.05|'+mode+'|'+TARGET[d])
                z[mode] = dict(point=float(vals.mean()),positive=int((vals>0).sum()))
            detail[d] = z
        avg = {}
        for arm in ('i1d1','i1d0'):
            for regime in 'DM':
                for mode in ('fixed','matched','auroc'):
                    for name,targets in [('seen',TARGET), ('held',CROSS)]:
                        y = [cells['cells',d+'|'+arm+'|'+regime+'|original','0.05|'+mode+'|'+targets[d]] for d in 'HW']
                        avg[f'{arm}/{regime}/{name}/{mode}'] = float(np.mean(y))
        main = 'M_minus_D|cross|i1d1|original'
        summary[panel] = dict(**details,intervals=limits,macro=avg,loss_same_target=detail,
                              main=metric(main),matched=metric(main,'matched'),
                              interaction=metric('augmentation_interaction|cross|original'))
        if panel=='989':
            g = cfg['screen_pp']
            def delta(d,role):
                return float(difference(cells,'M_minus_D|'+d+'|i1d1|original','0.05|fixed|'+role).mean())
            gate = dict(magnitude=metric(main)['point']*100 >= g['min_cross_recall'],
                        paired_lower=limits[main+'/0.05|fixed'][0]>0,
                        both_directions=all(delta(d,CROSS[d])>0 for d in 'HW'),
                        fpr_each=all(delta(d,'real')*100 <= g['max_fpr_rise_per_direction'] for d in 'HW'),
                        seen=metric('M_minus_D|seen|i1d1|original')['point']*100>=g['min_seen_recall_change'],
                        matched=metric(main,'matched')['point']>=0,
                        recalibrated=metric(main,'recalibrated')['point']>=0)
        else:
            gate['sensitivity'] = metric(main)['point']>=0
    assert result['gate']==receipt['gate']==gate and all(gate.values()) == receipt['pass_gate'] == result['pass_gate']
    return dict(gate=gate,pass_gate=all(gate.values()),draws=cfg['bootstrap_draws'],panels=summary)


if __name__ == '__main__':
    print(json.dumps(audit_scores(), allow_nan=False))
