"""Paired B10 estimates on aligned real, seen and held-out ancestor triplets."""

from itertools import product

import numpy as np


SEEDS = (101, 103, 107)
SOURCES = ('H', 'W')
ARMS = ('i1d1', 'i1d0')
METHODS = ('D', 'random', 'hard')
PAIRS = (('hard', 'random'), ('hard', 'D'), ('random', 'D'))
ROLES = ('real', 'seen', 'held')
RANKS = (('0.05', 21), ('0.01', 5))
HELD = '0.05:fixed:held'
MATCHED = 'matched5:held'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def align(global_ids, logits, target):
    ids = np.asarray(global_ids)
    values = np.asarray(logits)
    target = np.asarray(target)
    require(ids.ndim == 1 and ids.dtype.kind in 'iu' and values.shape == ids.shape
            and np.isfinite(values).all() and np.all(ids >= 0), 'Invalid score vector')
    require(target.dtype.kind in 'iu' and len(np.unique(ids)) == len(ids)
            and len(np.unique(target)) == target.size, 'Duplicate or invalid row index')
    order = ids.argsort()
    positions = np.searchsorted(ids[order], target)
    require((positions < ids.size).all() and np.array_equal(ids[order[positions]], target),
            'Score row absent from archive')
    return values[order[positions]].astype(np.float64)


def weights(rng, width, draws):
    sampled = rng.multinomial(width, np.full(width, 1 / width), size=draws)
    return np.vstack((np.ones(width, dtype=np.int16), sampled.astype(np.int16)))


def cutoff_at_mass(values, mass, rank):
    order = np.argsort(-values)
    cumulative = np.cumsum(mass[:, order], axis=1, dtype=np.int32)
    return values[order[np.argmax(cumulative >= rank, axis=1)]]


def endpoint(calibration, scores, dev_mass, cal_mass):
    size = scores.shape[1]
    real = scores[0]
    result = {}
    for alpha, rank in RANKS:
        cuts = cutoff_at_mass(calibration, cal_mass, rank)
        for label, row in zip(('fpr', 'seen', 'held'), scores):
            result[f'{alpha}:fixed:{label}'] = (dev_mass @ (row > cuts[0])) / size
            result[f'{alpha}:recalibrated:{label}'] = (dev_mass * (row > cuts[:, None])).sum(axis=1) / size
    budget = size * .05
    cuts = cutoff_at_mass(real, dev_mass, budget)
    above = (dev_mass * (real > cuts[:, None])).sum(axis=1)
    tied = (dev_mass * (real == cuts[:, None])).sum(axis=1)
    require(np.all((above < budget) & (above + tied >= budget)), 'Unattainable FPR budget')
    share = (budget - above) / tied
    order = real.argsort()
    sorted_real = real[order]
    prefix = np.zeros((len(dev_mass), size + 1), dtype=np.int32)
    np.cumsum(dev_mass[:, order], axis=1, out=prefix[:, 1:])
    for label, row in zip(ROLES[1:], scores[1:]):
        higher = (dev_mass * (row > cuts[:, None])).sum(axis=1)
        equal = (dev_mass * (row == cuts[:, None])).sum(axis=1)
        result[f'matched5:{label}'] = (higher + share * equal) / size
        left = np.searchsorted(sorted_real, row, side='left')
        right = np.searchsorted(sorted_real, row, side='right')
        credit = prefix[:, left] + prefix[:, right]
        result[f'auroc:{label}'] = (credit * dev_mass).sum(axis=1, dtype=np.int64) / (2 * size**2)
    return result


def summarize(block, seed_mass):
    per_seed = block[:, 0]
    draws = (block[:, 1:].T * seed_mass[1:]).sum(axis=1) / len(per_seed)
    omitted = (per_seed.sum() - per_seed) / (len(per_seed) - 1)
    return dict(mean=float(per_seed.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                seeds=per_seed.tolist(), omit=omitted.tolist(), positive=int((per_seed > 0).sum()))


def contrasts(series, seed_mass):
    paired = {}
    first = next(iter(series.values()))
    for candidate, control in PAIRS:
        for metric in first:
            blocks = np.stack([[[series[seed, source, arm, candidate][metric] -
                                 series[seed, source, arm, control][metric] for seed in SEEDS]
                                for source in SOURCES] for arm in ARMS])
            for arm, values in zip((*ARMS, 'interaction'), (*blocks, blocks[0] - blocks[1])):
                for source, deltas in zip((*SOURCES, 'macro'), (*values, values.mean(axis=0))):
                    key = f'{candidate}-{control}/{arm}/{source}'
                    paired.setdefault(key, {})[metric] = summarize(deltas, seed_mass)
    return paired


def gates(panels):
    first, nested = (panels[panel]['paired'] for panel in ('989', '993'))
    old = {}
    for method in ('hard', 'random'):
        both = [first[f'{method}-D/i1d1/{source}'] for source in SOURCES]
        macro = first[f'{method}-D/i1d1/macro']
        old[method] = dict(held_macro=macro[HELD]['mean'] >= .02,
                           held_directions=all(row[HELD]['mean'] > 0 for row in both),
                           positive_seeds=macro[HELD]['positive'] >= 2,
                           fpr=all(row['0.05:fixed:fpr']['mean'] <= .005 for row in both),
                           seen=macro['0.05:fixed:seen']['mean'] >= -.02,
                           equal_fpr=macro[MATCHED]['mean'] > 0,
                           panel993=nested[f'{method}-D/i1d1/macro'][HELD]['mean'] > 0)
    old['hard']['wins_random'] = first['hard-random/i1d1/macro'][HELD]['mean'] > 0
    diagnostics = {}
    for candidate, control in PAIRS:
        prefix = f'{candidate}-{control}/i1d1/'
        macro = first[prefix + 'macro'][MATCHED]
        diagnostics[candidate + '-' + control] = dict(
            both_positive=all(first[prefix + source][MATCHED]['mean'] > 0 for source in SOURCES),
            all_omissions_positive=min(macro['omit']) > 0,
            nested_positive=nested[prefix + 'macro'][MATCHED]['mean'] > 0,
            ci_contains_zero=macro['ci95'][0] <= 0 <= macro['ci95'][1])
    passes = all(diagnostics[pair][field] for pair in ('hard-random', 'hard-D')
                 for field in ('both_positive', 'all_omissions_positive', 'nested_positive'))
    return dict(b9=old, equal5=diagnostics, discuss_design=passes)


def transitions(patterns):
    require(patterns.shape[0] == len(SEEDS) and patterns.ndim == 2 and patterns.dtype.kind in 'iu'
            and np.all((patterns >= 0) & (patterns < 8)), 'Invalid D/random/hard bit code')
    masks = {method: (patterns & bit) != 0 for method, bit in zip(METHODS, (4, 2, 1))}
    tables = [np.bincount(row, minlength=8).tolist() for row in patterns]
    pairs = {}
    events = {}
    for candidate, control in PAIRS:
        after, before = masks[candidate], masks[control]
        added, removed = after & ~before, before & ~after
        plus, minus = added.sum(axis=1), removed.sum(axis=1)
        require(np.array_equal(plus - minus, after.sum(axis=1) - before.sum(axis=1)), 'Net count')
        for sign, mask in (('add', added), ('remove', removed)):
            events[candidate, control, sign] = mask.sum(axis=0)
        pairs[f'{candidate}-{control}'] = dict(
            add=plus.tolist(), remove=minus.tolist(), net=int(plus.sum() - minus.sum()),
            add_repeat=np.bincount(added.sum(axis=0), minlength=4).tolist(),
            remove_repeat=np.bincount(removed.sum(axis=0), minlength=4).tolist())
    joint = {}
    for sign in ('add', 'remove'):
        code = events['hard', 'D', sign] * 4 + events['random', 'D', sign]
        joint[sign] = np.bincount(code, minlength=16).reshape(4, 4).tolist()
    return dict(modes=tables, pairs=pairs, joint=joint,
                same_seed_unique=[int(np.any(patterns == code, axis=0).sum()) for code in range(8)])


def panel_results(panel, scores, rng, draws):
    dev_mass, cal_mass, seed_mass = (weights(rng, width, draws) for width in (int(panel), 400, 3))
    series, cells, switches, traces = {}, {}, {}, {}
    for source, arm in product(SOURCES, ARMS):
        codes = np.zeros((2, 3, 3, int(panel)), dtype=np.uint8)
        for seed_index, seed in enumerate(SEEDS):
            for method, bit in zip(METHODS, (4, 2, 1)):
                key = seed, source, arm, method
                cal, rows = scores[key]
                require(cal.shape == (400,) and rows.shape == (3, int(panel)), 'Panel size')
                series[key] = endpoint(cal, rows, dev_mass, cal_mass)
                thresholds = [float(np.sort(cal)[-rank]) for _, rank in RANKS]
                decisions = rows[None, :, :] > np.array(thresholds)[:, None, None]
                codes[:, :, seed_index] += decisions.astype(np.uint8) * bit
                offsets = rows[0] - thresholds[0]
                name = '-'.join(map(str, key))
                cells[name] = dict(thresholds=thresholds, counts=decisions.sum(axis=2).tolist(),
                                   real_margin_q05_q50_q95=np.quantile(offsets, [.05, .5, .95]).tolist(),
                                   points={label:float(values[0]) for label, values in series[key].items()})
        for rank_index, (alpha, _) in enumerate(RANKS):
            for role_index, role in enumerate(ROLES):
                name = f'{source}/{arm}/{alpha}/{role}'
                traces[name] = codes[rank_index, role_index]
                switches[name] = transitions(traces[name])
    return dict(cells=cells, paired=contrasts(series, seed_mass), switches=switches), traces
