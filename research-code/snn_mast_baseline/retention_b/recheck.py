"""Independent score-file and decision checks. Does not import screen or the trainer."""

from itertools import product
import math

import numpy as np

from b10_verify import Checks, check_contrasts, direct_samples


SEEDS = [211, 223, 227]
PAIRS = ['hard+G-D', 'hard+G-hard', 'hard-D']


def recheck(models, calibration, layouts, panels, draws):
    check = Checks()
    rng = np.random.default_rng(202612242)
    dev_rows = sorted(layouts[max(layouts)].ravel().tolist())
    for size in sorted(panels):
        result = panels[size]
        dev, cal, blocks = [rng.multinomial(width, [1/width] * width, draws) for width in (size, 400, 3)]
        dev = np.vstack([np.ones(size, dtype=int), dev]).astype(np.int32)
        cal = np.vstack([np.ones(400, dtype=int), cal]).astype(np.int32)
        series = {}
        for seed, source, arm in product(SEEDS, ('H', 'W'), ('i1d1', 'i1d0')):
            decisions = {}
            for method in ('D', 'hard', 'hard+G'):
                name = f'{seed}-{source}-{arm}-{method}'
                with np.load(models/name/'scores.npz', allow_pickle=False) as archive:
                    calibration_map = dict(zip(archive['cal_indices'], archive['calibration'].tolist(), strict=True))
                    original_map = dict(zip(archive['dev_indices'], archive['original'].tolist(), strict=True))
                    check.exact('cal_count', len(archive['cal_indices']), 400)
                    check.exact('dev_count', len(archive['dev_indices']), len(dev_rows))
                check.exact('cal_rows', sorted(calibration_map), sorted(calibration.tolist()))
                check.exact('dev_rows', sorted(original_map), dev_rows)
                values = np.array([calibration_map[index] for index in sorted(calibration_map)])
                order = (0, 1, 2) if source == 'H' else (0, 2, 1)
                scores = np.array([[original_map[index] for index in layouts[size][role]] for role in order])
                estimates, hits = direct_samples(values, scores, dev, cal)
                series[seed, source, arm, method] = estimates
                decisions[method] = hits
                cell = result['cells'][name]
                for position, (alpha, rank) in enumerate((('0.05', 21), ('0.01', 5))):
                    cut = sorted(values, reverse=True)[rank-1]
                    check.exact('cutoff', cut, cell['thresholds'][position])
                    check.exact('cal_fp', np.count_nonzero(values > cut), cell['cal_fp'][position])
                    for role, mask in enumerate(hits[alpha]):
                        check.exact('counts', np.count_nonzero(mask), cell['counts'][position][role])
                for metric, samples in estimates.items():
                    check.near('point', samples[0], cell['points'][metric])
            for pair in PAIRS:
                candidate, reference = pair.split('-')
                reported = result['switches'][seed, source, arm, pair]
                for position, alpha in enumerate(('0.05', '0.01')):
                    for role in range(3):
                        new = set(np.flatnonzero(decisions[candidate][alpha][role]))
                        old = set(np.flatnonzero(decisions[reference][alpha][role]))
                        check.exact('changes', [len(new-old), len(old-new)], reported[position][role])
        cfg = {'seeds': SEEDS, 'B': {'comparisons': PAIRS}}
        check_contrasts(check, cfg, series, blocks, result['paired'], {})
        for metrics in result['paired'].values():
            for summary in metrics.values():
                check.exact('positive', sum(value > 5e-15 for value in summary['seeds']), summary['positive'])
    return check


def verify_decision(check, panels, reported):
    def counts(label, role, size=989):
        rows = panels[size]['cells']
        return np.array([[rows[f'{seed}-{source}-i1d1-{label}']['counts'][0][role] for seed in SEEDS]
                         for source in 'HW'])

    first = panels[989]
    diff = counts('hard+G', 2) - counts('D', 2)
    fp = counts('hard+G', 0) - counts('D', 0)
    seen = counts('hard+G', 1) - counts('D', 1)
    lower = first['paired']['hard+G-D/i1d1/macro']['0.05:fixed:held']['ci95'][0]
    checks = dict(held_min=100*diff.sum() >= 2*6*989, lower_positive=lower > 5e-15,
                  seen_min=100*seen.sum() >= -2*6*989,
                  positive_seeds=np.count_nonzero(diff.sum(axis=0) > 0) >= 2,
                  nested_nonnegative=counts('hard+G', 2, 993).sum() >= counts('D', 2, 993).sum())
    for index, source in enumerate('HW'):
        matched = math.fsum(first['cells'][f'{seed}-{source}-i1d1-{label}']['points']['matched5:held'] * sign
                            for seed, (label, sign) in product(SEEDS, [('D', -1), ('hard+G', 1)]))
        checks[source + '_fixed_positive'] = diff[index].sum() > 0
        checks[source + '_matched_positive'] = matched > 1.5e-14
        checks[source + '_fpr_max'] = fp[index].sum()*200 <= 3*989
    guard = dict(primary_pass=all(checks.values()),
                 W_fpr_lower_than_hard=counts('hard+G', 0)[1].sum() < counts('hard', 0)[1].sum(),
                 H_matched_gain_over_D=checks['H_matched_positive'])
    check.exact('screen', reported['primary_checks'], checks)
    check.exact('promotion', reported['primary_pass'], all(checks.values()))
    check.exact('increment', reported['G_checks'], guard)
    check.exact('credit', reported['G_credit'], all(guard.values()))
