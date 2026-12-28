"""Three-condition retention screen. All internal rates are fractions, not pp."""

from itertools import product

import numpy as np

from retention import ARMS, CONDITIONS, PAIRS, SEEDS, require
from b10_stats import align, endpoint, summarize, weights


RANKS = (21, 5)
HELD = '0.05:fixed:held'
FPR = '0.05:fixed:fpr'
SEEN = '0.05:fixed:seen'
MATCHED = 'matched5:held'


def load(path, calibration, development, layout, source):
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {'cal_indices', 'dev_indices', 'calibration', 'original'}, 'Score schema')
        require(np.array_equal(np.sort(data['cal_indices']), calibration)
                and np.array_equal(np.sort(data['dev_indices']), development), 'Unexpected cohort')
        cuts = align(data['cal_indices'], data['calibration'], calibration)
        ordered = layout if source == 'H' else layout[[0, 2, 1]]
        rows = align(data['dev_indices'], data['original'], ordered)
    require(cuts.shape == (400,) and rows.shape == layout.shape and len(rows) == 3, 'Role axes')
    return cuts, rows


def differences(series, seed_mass):
    result = {}
    for candidate, control in PAIRS:
        for metric in next(iter(series.values())):
            block = np.array([[[series[seed, source, arm, candidate][metric] -
                                series[seed, source, arm, control][metric] for seed in SEEDS]
                               for source in 'HW'] for arm in ARMS])
            for arm, values in zip((*ARMS, 'interaction'), (*block, block[0] - block[1]), strict=True):
                for source, array in zip(('H', 'W', 'macro'), (*values, values.mean(axis=0)), strict=True):
                    summary = summarize(array, seed_mass)
                    summary['positive'] = sum(round(value, 14) > 0 for value in summary['seeds'])
                    key = f'{candidate}-{control}/{arm}/{source}'
                    result.setdefault(key, {})[metric] = summary
    return result


def panel(models, calibration, development, layout, rng, draws):
    size = layout.shape[1]
    dev_mass, cal_mass, seed_mass = [weights(rng, width, draws) for width in (size, 400, len(SEEDS))]
    estimates, endpoints, switches = {}, {}, {}
    for seed, source, arm in product(SEEDS, 'HW', ARMS):
        masks = {}
        for condition in CONDITIONS:
            key = seed, source, arm, condition
            name = '-'.join(map(str, key))
            cal, rows = load(models/name/'scores.npz', calibration, development, layout, source)
            series = endpoint(cal, rows, dev_mass, cal_mass)
            estimates[key] = series
            cuts = np.sort(cal)[-np.array(RANKS)]
            hits = rows[None, :, :] > cuts[:, None, None]
            masks[condition] = hits
            endpoints[name] = dict(thresholds=cuts.tolist(), counts=hits.sum(axis=2).tolist(),
                                   cal_fp=(cal > cuts[:, None]).sum(axis=1).tolist(),
                                   points={metric: float(values[0]) for metric, values in series.items()})
        for candidate, control in PAIRS:
            after, before = masks[candidate], masks[control]
            added = (after & ~before).sum(axis=2)
            removed = (~after & before).sum(axis=2)
            require(np.array_equal(added - removed, after.sum(axis=2) - before.sum(axis=2)), 'Net change')
            switches[seed, source, arm, candidate + '-' + control] = np.stack((added, removed), axis=2).tolist()
    return dict(cells=endpoints, switches=switches, paired=differences(estimates, seed_mass))


def decision(panels):
    main, nested = (panels[size]['paired'] for size in (989, 993))
    key = 'hard+G-D/i1d1/'
    macro = main[key + 'macro']
    checks = dict(held_min=round(macro[HELD]['mean'], 14) >= .02,
                  lower_positive=round(macro[HELD]['ci95'][0], 14) > 0,
                  seen_min=round(macro[SEEN]['mean'], 14) >= -.02,
                  positive_seeds=macro[HELD]['positive'] >= 2,
                  nested_nonnegative=round(nested[key + 'macro'][HELD]['mean'], 14) >= 0)
    for source in 'HW':
        values = main[key + source]
        checks[source + '_fixed_positive'] = round(values[HELD]['mean'], 14) > 0
        checks[source + '_matched_positive'] = round(values[MATCHED]['mean'], 14) > 0
        checks[source + '_fpr_max'] = round(values[FPR]['mean'], 14) <= .005
    guard = dict(primary_pass=all(checks.values()),
                 W_fpr_lower_than_hard=round(main['hard+G-hard/i1d1/W'][FPR]['mean'], 14) < 0,
                 H_matched_gain_over_D=checks['H_matched_positive'])
    return dict(primary_checks=checks, primary_pass=all(checks.values()),
                G_checks=guard, G_credit=all(guard.values()))


def tables(panels):
    points, changes, paired = [], [], []
    for size, block in panels.items():
        for name, cell in block['cells'].items():
            seed, source, arm, label = name.split('-')
            for index, rank in enumerate(RANKS):
                fp, seen, held = cell['counts'][index]
                row = dict(n=size, seed=seed, train=source, arm=arm, condition=label, rank=rank,
                           threshold=cell['thresholds'][index], cal_n=400, cal_fp=cell['cal_fp'][index],
                           fp=fp, seen=seen, held=held, fpr_pct=100*fp/size, seen_pct=100*seen/size,
                           held_pct=100*held/size)
                for metric in ('matched5:seen', MATCHED, 'auroc:seen', 'auroc:held'):
                    row[metric + '_pct'] = 100*cell['points'][metric] if index == 0 else ''
                points.append(row)
        for (seed, source, arm, pair), matrix in block['switches'].items():
            for rank, (real, seen, held) in zip(RANKS, matrix, strict=True):
                changes.append(dict(n=size, seed=seed, train=source, arm=arm, pair=pair, rank=rank,
                                    fp_added=real[0], fp_corrected=real[1], seen_rescued=seen[0],
                                    seen_lost=seen[1], held_rescued=held[0], held_lost=held[1]))
        for key, metrics in block['paired'].items():
            pair, arm, source = key.split('/')
            for metric, result in metrics.items():
                low, high = result['ci95']
                row = dict(n=size, pair=pair, arm=arm, train=source, metric=metric,
                           mean_pp=100*result['mean'], low_pp=100*low, high_pp=100*high,
                           positive=result['positive'])
                for field in ('seeds', 'omit'):
                    for seed, value in zip(SEEDS, result[field], strict=True):
                        row[f'{field}_{seed}_pp'] = 100*value
                paired.append(row)
    return {'endpoints.csv': points, 'switches.csv': changes, 'paired.csv': paired}
