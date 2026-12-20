"""Independently reconstruct B4 panel points, pairing and primary bootstrap."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

from b3_data import report
from b4_protocol import context, inputs
from readout import read_json, require, sha
import numpy as np
import torch

GENERATOR = {'H': 'hunyuan', 'W': 'wan'}
ROLES = ('real', 'hunyuan', 'wan')
RANKS = (('0.05', 21), ('0.01', 5))


def assert_close(want, actual, key):
    require(np.allclose(want, actual, rtol=0, atol=1e-12), f'Independent B4 mismatch: {key}')


def point_metrics(real, hunyuan, wan, calibration):
    """Count decisions and enumerate the empirical ROC independently."""
    scores = (real, hunyuan, wan)
    metrics = {f'{alpha}|{mode}|{role}': float(np.count_nonzero(score > sorted(calibration)[-rank]) / len(score))
               for alpha, rank in RANKS for mode in ('fixed', 'recalibrated')
               for role, score in zip(ROLES, scores, strict=True)}
    budget = len(real) / 20
    boundary = sorted(real, reverse=True)[int(budget)]
    mass = np.count_nonzero(real == boundary)
    portion = (budget - np.count_nonzero(real > boundary)) / mass
    for role, score in zip(ROLES[1:], scores[1:], strict=True):
        metrics[f'0.05|matched|{role}'] = float(
            (np.count_nonzero(score > boundary) + portion * np.count_nonzero(score == boundary)) / len(score))
        higher = np.count_nonzero(score[:, None] > real)
        tied = np.count_nonzero(score[:, None] == real)
        metrics[f'0.05|auroc|{role}'] = float((higher + tied / 2) / (len(real) * len(score)))
    return metrics


def switch_metrics(original, short, cal):
    measurements = {}
    for alpha, rank in RANKS:
        threshold = sorted(cal)[-rank]
        for j, role in enumerate(ROLES):
            old, new = original[j] > threshold, short[j] > threshold
            correct_old = old == (j > 0)
            correct_new = new == (j > 0)
            shift = short[j].astype(np.float64) - original[j].astype(np.float64)
            for name, result in (('new_errors', correct_old & ~correct_new),
                                 ('corrections', ~correct_old & correct_new), ('logit_shift', shift),
                                 ('absolute_logit_shift', np.abs(shift))):
                measurements[f'{alpha}|{name}|{role}'] = float(result.mean())
    return measurements


def verify_summaries(actual, expected, label):
    require(actual.keys() == expected.keys(), f'Metric set mismatch: {label}')
    for metric, values in expected.items():
        count = len(values)
        assert_close(values, actual[metric]['per_seed'], (label, metric, 'seeds'))
        assert_close(sum(values) / count, actual[metric]['point'], (label, metric, 'point'))
        assert_close([(sum(values)-value)/(count-1) for value in values],
                     actual[metric]['leave_one_seed_out'], (label, metric, 'leave one out'))


def bootstrap(cfg, rng, layouts, panels, arrays):
    """Rebuild preregistered intervals for the five decisive original-view contrasts."""
    findings = {}
    for name, layout in layouts.items():
        n = layout.shape[1]
        k = cfg['clean_calibration_real']
        m = len(cfg['seeds'])
        draws = cfg['bootstrap_draws']
        dev_weight, cal_weight, seed_weight = [rng.multinomial(size, np.full(size, 1/size), size=draws)
                                               for size in (n, k, m)]
        table = panels[name]['contrasts']
        snn = {}
        for arm in cfg['arms']:
            direction_deltas = []
            for direction, target in (('H', 2), ('W', 1)):
                draws_by_seed = []
                for seed in cfg['seeds']:
                    variants = []
                    for regime in ('D', 'M'):
                        pred, cal = arrays[name, seed, direction, arm, regime]
                        threshold = sorted(cal)[-21]
                        cal_sorted = np.argsort(-cal)
                        ranks = (np.cumsum(cal_weight[:, cal_sorted], axis=1) <= 20).sum(axis=1)
                        cut = cal[cal_sorted[ranks]]
                        variants.append(np.stack([dev_weight @ (pred[target] > threshold) / n,
                                                  dev_weight @ (pred[0] > threshold) / n,
                                                  np.einsum('ij,ij->i', dev_weight, pred[target] > cut[:, None]) / n]))
                    draws_by_seed.append(variants[1] - variants[0])
                direction_deltas.append(np.stack(draws_by_seed))
            h, w = direction_deltas
            for direction, target, data in (('H', 'wan', h), ('W', 'hunyuan', w)):
                entries = table[f'M_minus_D|{direction}|{arm}|original']
                for key, values in (('0.05|fixed|'+target, data[:,0]), ('0.05|fixed|real', data[:,1])):
                    draws_values = np.einsum('ij,ji->i', seed_weight, values) / m
                    assert_close(np.quantile(draws_values, [.025,.975]), entries[key]['ci95'], (name, arm, direction, key))
            overall = (h+w)/2
            snn[arm] = overall
            for mode, j in (('fixed', 0), ('recalibrated', 2)):
                values = np.einsum('ij,ji->i', seed_weight, overall[:,j]) / m
                expected = table[f'M_minus_D|cross|{arm}|original'][f'0.05|{mode}']['ci95']
                assert_close(np.quantile(values, [.025,.975]), expected, (name, arm, mode, 'bootstrapped'))
                findings[f'{name}/{arm}/{mode}'] = expected
        values = np.einsum('ij,ji->i', seed_weight, (snn['i1d1'] - snn['i1d0'])[:,0]) / m
        claimed = table['augmentation_interaction|cross|original']['0.05|fixed']['ci95']
        assert_close(np.quantile(values, [.025,.975]), claimed, (name, 'interaction', 'bootstrapped'))
    return findings


def collect(root, result, cfg, layouts, indices):
    arrays = {}
    cells = defaultdict(lambda: defaultdict(list))
    switches = defaultdict(lambda: defaultdict(list))
    dev = np.sort(layouts['993'].ravel())
    maps = {panel: np.searchsorted(dev, layout) for panel, layout in layouts.items()}
    require(all(np.array_equal(dev[maps[p]], layout) for p, layout in layouts.items()), 'Panel lookup')
    for seed, direction, arm, regime in product(cfg['seeds'], GENERATOR, cfg['arms'], cfg['regimes']):
        name = f'{seed}-{direction}-{arm}-{regime}'
        source = root / 'models' / name
        meta = result['models'][name]
        require(sha(source / 'complete.json') == meta['receipt_sha256'] and
                sha(source / 'scores.npz') == meta['scores_sha256'], f'Independent file identity: {name}')
        with np.load(source / 'scores.npz', allow_pickle=False) as handle:
            require(np.array_equal(handle['dev_indices'], dev) and
                    np.array_equal(handle['cal_indices'], indices['calibration']), 'Global score indices')
            calibration = handle['calibration']
            for panel, order in maps.items():
                original, short = (handle[view][order] for view in cfg['views'])
                arrays[panel, seed, direction, arm, regime] = (original, calibration)
                for view, score in zip(cfg['views'], (original, short), strict=True):
                    name = '|'.join((direction, arm, regime, view))
                    for key, value in point_metrics(*score, calibration).items():
                        cells[panel, name][key].append(value)
                name = '|'.join((direction, arm, regime))
                for key, value in switch_metrics(original, short, calibration).items():
                    switches[panel, name][key].append(value)
    return arrays, cells, switches


def check_contrasts(cfg, panels, cells):
    count = 0
    for panel, contrast in panels.items():
        table = contrast['contrasts']
        for arm, regime, view, direction in product(cfg['arms'], cfg['regimes'], cfg['views'], GENERATOR):
            other = 'W' if direction == 'H' else 'H'
            same = cells[panel, f'{direction}|{arm}|{regime}|{view}']
            cross = cells[panel, f'{other}|{arm}|{regime}|{view}']
            expected = {key: (np.asarray(value)-cross[key]).tolist()
                        for key, value in same.items() if key.endswith('|'+GENERATOR[direction])}
            verify_summaries(table[f'migration_loss|{direction}|{arm}|{regime}|{view}'], expected,
                             (panel, direction, arm, regime, view))
            count += len(expected)*len(cfg['seeds'])
    return count


def main(root, output):
    started = perf_counter()
    cfg, key = context(root)
    _, indices, layouts, cohorts = inputs(root, cfg)
    result_file = root / 'result.json'
    result = read_json(result_file)
    require(read_json(root / 'queue-exit.json')['exit_code'] == 0 and
            all(result[k] == v for k,v in key.items()) and result['panel'] == cohorts and
            result['seeds'] == cfg['seeds'] and len(result['models']) == cfg['models'] and
            sha(root / 'first-block.json') == result['first_block_sha256'] and
            sha(root / 'views.json') == result['views_sha256'], 'B4 result envelope')
    panels = result['results']
    arrays, cells, switches = collect(root, result, cfg, layouts, indices)
    for family, actual in (('cells', cells), ('switches', switches)):
        for (panel, name), metrics in actual.items():
            verify_summaries(panels[panel][family][name], metrics, (panel, family, name))
    checked = sum(len(metrics)*len(cfg['seeds']) for metrics in [*cells.values(), *switches.values()])
    checked += check_contrasts(cfg, panels, cells)
    intervals = bootstrap(cfg, np.random.default_rng(cfg['bootstrap_seed']), layouts, panels, arrays)
    report(output, dict(**key, result_sha256=sha(result_file), matrix_models=len(result['models']),
           point_checks=checked, primary_intervals=intervals, panels=cohorts, cpu_seconds=perf_counter()-started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    torch.set_num_threads(2)
    args = parser.parse_args()
    main(args.root, args.output)
