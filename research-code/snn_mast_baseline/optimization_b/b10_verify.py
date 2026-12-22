"""Direct reconstruction from sealed score files. No imports from the main evaluator."""

from collections import Counter
from itertools import product
import json
import math

import numpy as np


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.maximum = 0.

    def exact(self, kind, actual, expected):
        if actual != expected:
            raise ValueError(f'{kind}: exact comparison failed: {actual} != {expected}')
        self.counts[kind] += 1

    def near(self, kind, actual, expected):
        left, right = np.asarray(actual), np.asarray(expected)
        if left.shape != right.shape:
            raise ValueError(f'{kind}: shape mismatch')
        error = float(np.max(np.abs(left - right)))
        if not error <= 1e-12:
            raise ValueError(f'{kind}: difference {error}, {actual} vs {expected}')
        self.maximum = max(self.maximum, error)
        self.counts[kind] += int(left.size)


def direct_samples(cal, rows, weights, cal_weights):
    size = len(rows[0])
    labels = ('fpr', 'seen', 'held')
    estimates, decisions = {}, {}
    cal_order = np.argsort(cal)[::-1]
    repeated = np.repeat(cal[cal_order][None, :], len(cal_weights), axis=0)
    resampled = np.repeat(repeated.ravel(), cal_weights[:, cal_order].ravel()).reshape(len(cal_weights), -1)
    for alpha, rank in [('0.05', 21), ('0.01', 5)]:
        cutoff = sorted(cal, reverse=True)[rank - 1]
        mask = rows > cutoff
        decisions[alpha] = mask
        for index, label in enumerate(labels):
            estimates[alpha + ':fixed:' + label] = weights[:, mask[index]].sum(axis=1) / size
            crossed = rows[index] > resampled[:, rank - 1, None]
            estimates[alpha + ':recalibrated:' + label] = np.einsum('ij,ij->i', weights, crossed) / size
    order = np.argsort(rows[0])[::-1]
    real_sample = np.repeat(np.tile(rows[0, order], len(weights)), weights[:, order].ravel()).reshape(-1, size)
    limit = size / 20
    boundary = real_sample[:, math.ceil(limit) - 1, None]
    tie_weight = (limit - (real_sample > boundary).sum(axis=1)) / (real_sample == boundary).sum(axis=1)
    for index, label in [(1, 'seen'), (2, 'held')]:
        fake = rows[index]
        mass = (fake > boundary) + tie_weight[:, None] * (fake == boundary)
        estimates['matched5:' + label] = np.einsum('ij,ij->i', weights, mass) / size
        both = np.concatenate([rows[0], fake])
        sorted_ids = np.argsort(both)
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(both[sorted_ids]))]
        ranks = []
        for offset in range(0, len(weights), 128):
            ordered = weights[offset:offset+128, sorted_ids % size]
            negative = np.add.reduceat(ordered * (sorted_ids < size), starts, axis=1, dtype=np.int32)
            positive = np.add.reduceat(ordered * (sorted_ids >= size), starts, axis=1, dtype=np.int32)
            credit = negative.cumsum(axis=1) - .5 * negative
            ranks.append((credit * positive).sum(axis=1) / size**2)
        estimates['auroc:' + label] = np.concatenate(ranks)
    return estimates, decisions


def check_original(check, name, cal, samples, hits, cell, old, reference):
    for position, (alpha, rank, count_label) in enumerate([('0.05', 21, '5'), ('0.01', 5, '1')]):
        threshold = sorted(cal, reverse=True)[rank - 1]
        check.exact('threshold', threshold, cell['thresholds'][position])
        check.exact('b9_threshold', threshold, old['thresholds'][str(rank)])
        for index, label in enumerate(('real', 'seen', 'held')):
            count = int(np.count_nonzero(hits[alpha][index]))
            check.exact('hits', count, cell['counts'][position][index])
            check.exact('b9_hits', count, old['integer_counts'][count_label][label])
    for metric, values in samples.items():
        check.near('point', values[0], cell['points'][metric])
        check.near('b9_point', values[0], old[metric])
    if name.endswith('-D'):
        for column in ('fpr', 'held', 'seen'):
            check.near('b4_fixed', samples['0.05:fixed:' + column][0], reference[name][column])
        check.near('b4_matched', samples['matched5:held'][0], reference[name]['held_equal_fpr'])
        check.near('b4_auc', samples['auroc:held'][0], reference[name]['held_auroc'])


def check_switches(check, source, arm, seeds, masks, tables, archived, traces):
    for alpha, count_label in [('0.05', '5'), ('0.01', '1')]:
        for role_idx, role in enumerate(('real', 'seen', 'held')):
            key = f'{source}/{arm}/{alpha}/{role}'
            table = tables[key]
            per_seed = []
            for seed in seeds:
                triples = zip(*(masks[seed, method][alpha][role_idx] for method in ('D', 'random', 'hard')))
                pattern = [int(''.join(str(int(value)) for value in values), 2) for values in triples]
                per_seed.append(pattern)
            check.exact('global_trace', per_seed, traces[key].tolist())
            check.exact('modes', [[row.count(code) for code in range(8)] for row in per_seed], table['modes'])
            check.exact('mode_distinct', [sum(code in group for group in zip(*per_seed)) for code in range(8)],
                        table['same_seed_unique'])
            size = len(per_seed[0])
            changes = {}
            for candidate, control in [('hard','D'), ('random','D'), ('hard','random')]:
                pair = candidate + '-' + control
                facts = table['pairs'][pair]
                delta = 0
                for sign, new, old, field in [
                        ('add', candidate, control, 'added_false_positives' if role_idx == 0 else 'rescued'),
                        ('remove', control, candidate, 'corrected_false_positives' if role_idx == 0 else 'new_misses')]:
                    frequency = Counter()
                    for index, seed in enumerate(seeds):
                        positive = set(np.flatnonzero(masks[seed, new][alpha][role_idx]))
                        negative = set(np.flatnonzero(masks[seed, old][alpha][role_idx]))
                        events = positive - negative
                        frequency.update(events)
                        check.exact('transfers', len(events), facts[sign][index])
                        previous = archived[f'{seed}-{source}-{arm}/{pair}/{count_label}/{role}']
                        check.exact('b9_transfers', len(events), previous[field])
                        delta += len(events) if sign == 'add' else -len(events)
                    changes[pair, sign] = [frequency[index] for index in range(size)]
                    check.exact('repeat', [changes[pair, sign].count(num) for num in range(4)], facts[sign + '_repeat'])
                check.exact('net', delta, facts['net'])
            for sign in ('add', 'remove'):
                paired = Counter(zip(changes['hard-D', sign], changes['random-D', sign]))
                check.exact('repeat_joint', [[paired[left, right] for right in range(4)] for left in range(4)],
                            table['joint'][sign])


def check_contrasts(check, cfg, series, blocks, paired, archived):
    for pair in cfg['B']['comparisons']:
        candidate, control = pair.split('-')
        for metric in next(iter(series.values())):
            for arm, source in product(['i1d1', 'i1d0', 'interaction'], ['H', 'W', 'macro']):
                directions = ['H', 'W'] if source == 'macro' else [source]
                arms = ['i1d1', 'i1d0'] if arm == 'interaction' else [arm]
                values = []
                for seed in cfg['seeds']:
                    by_arm = []
                    for model in arms:
                        rows = [series[seed, direction, model, candidate][metric] -
                                series[seed, direction, model, control][metric] for direction in directions]
                        by_arm.append(np.mean(rows, axis=0))
                    values.append(by_arm[0] if len(by_arm) == 1 else by_arm[0] - by_arm[1])
                key = f'{pair}/{arm}/{source}'
                reported = paired[key][metric]
                estimate = np.array(values)[:, 0]
                leave_out = [float(np.delete(estimate, index).mean()) for index in range(3)]
                bootstrap = np.einsum('ij,ji->i', blocks, np.array(values)[:, 1:]) / 3
                interval = np.percentile(bootstrap, [2.5, 97.5])
                check.near('seed_delta', estimate, reported['seeds'])
                check.near('leave_one_out', leave_out, reported['omit'])
                check.near('mean', estimate.mean(), reported['mean'])
                check.near('paired_ci', interval, reported['ci95'])
                if key in archived:
                    reference = archived[key][metric]
                    check.near('b9_ci', interval, reference['ci95'])
                    check.near('b9_mean', estimate.mean(), reference['mean'])
                    check.near('b9_omit', [min(leave_out), max(leave_out)], reference['leave_one_seed_out'])


def verify_training(check, src, report, arrays):
    for name, summary in report['selections'].items():
        seed, source, arm, method = name.split('-')
        baseline = f'{seed}-{source}-{arm}-D'
        folder = src['b4']/'models'/baseline
        ledger = json.loads((folder/'schedule.json').read_text())['visits_by_row']
        selected = json.loads((src['b9']/'models'/name/'selection.json').read_text())
        item = src['b6_input']['models'][baseline]
        ids = [index for index, label in zip(item['train'], item['labels']) if label == 0]
        check.exact('real_indices', ids, arrays['real_ids'].tolist())
        counts = [selected.get(str(index), 0) for index in ids]
        exposure = [ledger[str(index)] for index in ids]
        check.exact('selection', counts, arrays[name].tolist())
        check.exact('exposure', exposure, arrays[f'{seed}-{source}-exposures'].tolist())
        rates = [num / visits for num, visits in zip(counts, exposure)]
        check.exact('unselected', counts.count(0), summary['zero'])
        check.exact('median', sorted(counts)[199], summary['median'])
        check.near('hhi', sum(value**2 for value in counts) / 1224**2, summary['hhi'])
        check.near('adjusted_hhi', math.fsum(value**2 for value in rates) / math.fsum(rates)**2, summary['rate_hhi'])
        if report['O_train_npz'][baseline] is None:
            continue
        with np.load(src['b6']/'models'/baseline/'train.npz', allow_pickle=False) as data:
            by_id = dict(zip(data['indices'], data['O'].ravel().tolist()))
        scores = [by_id[index] for index in ids]
        check.near('train_O', scores, arrays[baseline + '-O'])
        for kind, mass in [('all', [1]*399), ('selected', counts), ('adjusted', rates)]:
            mean = math.fsum(weight * value for weight, value in zip(mass, scores)) / math.fsum(mass)
            check.near('O_mean', mean, summary['logit_' + kind])
            check.near('O_margin', mean - item['cutoffs'][0], summary['margin_' + kind])
    for row in report['overlaps']:
        top = []
        for key in ('first', 'second'):
            ordered = sorted(zip(arrays[row[key]].tolist(), arrays['real_ids'].tolist()),
                             key=lambda pair: (-pair[0], pair[1]))
            top.append(set(index for _, index in ordered[:10]))
        check.exact('top10', len(top[0].intersection(top[1])), row['top10_shared'])
    for row in report['top10_across_seeds']:
        frequencies = Counter()
        for seed in (101, 103, 107):
            name = f"{seed}-{row['source']}-{row['arm']}-{row['method']}"
            counts = json.loads((src['b9']/'models'/name/'selection.json').read_text())
            frequencies.update(sorted(counts, key=lambda key: (-counts[key], int(key)))[:10])
        check.exact('top10_distinct', len(frequencies), row['distinct'])
        for number in (1, 2, 3):
            check.exact('top10_repeated', list(frequencies.values()).count(number), row[f'in_{number}_seeds'])


def previous_gates(check, panels, gates):
    def totals(method, column, size=989):
        cells = panels[str(size)]['cells']
        return np.array([[cells[f'{seed}-{direction}-i1d1-{method}']['counts'][0][column]
                          for seed in (101, 103, 107)] for direction in ('H', 'W')])
    for method in ('random', 'hard'):
        held = totals(method, 2) - totals('D', 2)
        fpr = totals(method, 0) - totals('D', 0)
        seen = totals(method, 1) - totals('D', 1)
        matched = panels['989']['cells']
        gains = [matched[f'{seed}-{direction}-i1d1-{method}']['points']['matched5:held'] -
                 matched[f'{seed}-{direction}-i1d1-D']['points']['matched5:held']
                 for seed in (101,103,107) for direction in ('H','W')]
        measured = dict(held_macro=held.sum()*100 >= 2*6*989, held_directions=min(held.sum(axis=1)) > 0,
                        positive_seeds=np.count_nonzero(held.sum(axis=0) > 0) >= 2,
                        fpr=max(fpr.sum(axis=1))*200 <= 3*989, seen=seen.sum()*100 >= -2*6*989,
                        equal_fpr=math.fsum(gains)>0, panel993=totals(method,2,993).sum()>totals('D',2,993).sum())
        if method == 'hard':
            measured['wins_random'] = totals('hard',2).sum() > totals('random',2).sum()
        check.exact('b9_integer_gates', measured, gates['b9'][method])


def verify(src, training, train_arrays, panels, traces, gates):
    check = Checks()
    cfg = src['contract']
    verify_training(check, src, training, train_arrays)
    prior = json.loads((src['b9']/'analysis.json').read_text())
    check.exact('b9_gate', gates['b9'], prior['gates'])
    previous_gates(check, panels, gates)
    check.exact('b9_result', all(gates['b9']['hard'].values()), False)
    rng = np.random.default_rng(5107103)
    input_rows = src['b6_input']
    for panel in ('989', '993'):
        table = panels[panel]
        old = prior['panels'][panel]
        dev, cal, seeds = [rng.multinomial(size, [1/size] * size, 4000) for size in (int(panel), 400, 3)]
        dev = np.vstack([np.ones(int(panel), dtype=int), dev]).astype(np.int32)
        cal = np.vstack([np.ones(400, dtype=int), cal]).astype(np.int32)
        series = {}
        for source, arm in product(('H','W'), ('i1d1','i1d0')):
            roles = [0, 1, 2] if source == 'H' else [0, 2, 1]
            mask = {}
            for seed, method in product(cfg['seeds'], ('D', 'random', 'hard')):
                name = f'{seed}-{source}-{arm}-{method}'
                path = src['b4' if method == 'D' else 'b9']/'models'/name/'scores.npz'
                with np.load(path, allow_pickle=False) as data:
                    calibration = dict(zip(data['cal_indices'], data['calibration'].tolist()))
                    development = dict(zip(data['dev_indices'], data['original'].tolist()))
                check.exact('cal_axis', sorted(calibration), sorted(input_rows['cal']))
                check.exact('dev_axis', sorted(development), sorted(input_rows['dev']))
                cuts = np.array([calibration[index] for index in input_rows['cal']])
                rows = np.array([[development[index] for index in input_rows['layouts'][panel][role]] for role in roles])
                samples, hits = direct_samples(cuts, rows, dev, cal)
                mask[seed, method] = hits
                series[seed, source, arm, method] = samples
                check_original(check, name, cuts, samples, hits, table['cells'][name], old['cells'][name],
                               src['refs']['panels'][panel]['cells'])
            check_switches(check, source, arm, cfg['seeds'], mask, table['switches'], old['switches'], traces[panel])
        check_contrasts(check, cfg, series, seeds, table['paired'], old['paired'])
    actual = []
    for pair in ('hard-random','hard-D'):
        key = pair + '/i1d1/'
        first, nested = (panels[panel]['paired'] for panel in ('989', '993'))
        values = first[key+'macro']['matched5:held']
        positive = all(sum(first[key+source]['matched5:held']['seeds']) > 0 for source in ('H','W'))
        omissions = all(sum(values['seeds']) > omitted for omitted in values['seeds'])
        stable = sum(nested[key+'macro']['matched5:held']['seeds']) > 0
        actual.extend([positive, omissions, stable])
        for field, expected in zip(('both_positive','all_omissions_positive','nested_positive'), (positive, omissions, stable)):
            check.exact('diagnostic', gates['equal5'][pair][field], expected)
    check.exact('decision', all(actual), gates['discuss_design'])
    for source, targets in src['cfg']['expected_989_i1d1_net_held_real'].items():
        for pair, expected in targets.items():
            values = [panels['989']['switches'][f'{source}/i1d1/0.05/{role}']['pairs'][pair]['net']
                      for role in ('held', 'real')]
            check.exact('reference_net', values, expected)
    check.exact('D_reference_count', check.counts['b4_fixed'], 72)
    return dict(counts=dict(check.counts), total=sum(check.counts.values()), max_abs_error=check.maximum)
