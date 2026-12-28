"""Offline reconstruction from compact receipts. Raw-score intervals require the cloud audit."""

import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys


CODE = Path(__file__).resolve().parent
DOCS = CODE.parents[2]/'research/records/2026-12-24-snn-retention/b'
SEEDS = ('211', '223', '227')
ARMS = ('i1d1', 'i1d0')
REGIMES = {'D':('D', 'False', 0), 'hard':('hard', 'False', 1224), 'hard+G':('hard', 'True', 1224)}
PAIRS = ('hard+G-D', 'hard+G-hard', 'hard-D')
RECEIPT_SHA256 = 'd66e8f346f757dfa912bce4f8bada9d2180aae3b6700fe4bf06b94367884ad17'
QUARANTINE_SHA256 = 'efaffe1ac1c58e6d3b1dc1d7ace09151496778fd55c44dcc08e59efadb5c12ab'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def close(actual, expected):
    require(isclose(float(actual), expected, rel_tol=0, abs_tol=1e-10), (actual, expected))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def document(name):
    return json.loads((DOCS/name).read_bytes())


def index(name, fields, size):
    with (DOCS/'tables'/name).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[field] for field in fields.split()):row for row in rows}
    require(len(keyed) == len(rows) == size, name)
    return keyed


def inventory():
    require(digest(DOCS/'quarantine.json') == QUARANTINE_SHA256, 'Cloud quarantine receipt')
    first, last = document('materials.json'), document('quarantine.json')
    require(last['materials_sha256'] == digest(DOCS/'materials.json') and first['code_sha256'] == digest(CODE/'materials.py')
            and last['source_sha256'] == digest(CODE/'quarantine.py'), 'Inventory identity')
    previous = first['after_test']['keys']
    for source in first['exclusions'].values():
        previous -= source['additional_removed']
        require(previous == source['left'], 'Exclusion ledger')
    require(previous == first['ceiling']['keys'] and last['withheld_keys'] == sum(last['alert_combinations'].values()),
            'Quarantine ledger')
    for label in ('keys', 'rows'):
        require(first['ceiling'][label] - last['withheld_' + label] == last['metadata_remaining_' + label], label)
    require(sum(last['strata'].values()) == sum(last['cluster_sizes'].values()) == last['metadata_remaining_keys']
            and sum(int(size)*count for size, count in last['cluster_sizes'].items()) == last['metadata_remaining_rows']
            and not any(first['accepted'].values()) and not last['admitted_keys']
            and not first['media_opened'] and not first['independent_panel_opened']
            and not first['applied_allocation'] and not any(item['admitted'] for item in first['external'].values()),
            'Source counts or access')
    print('Metadata-only keys:', last['metadata_remaining_keys'], 'Admitted:', last['admitted_keys'])


def check_receipts():
    require(digest(DOCS/'tables/receipt.json') == RECEIPT_SHA256, 'Cloud analysis receipt')
    receipt = document('tables/receipt.json')
    checks = receipt['checks']
    require(receipt['commit'] == receipt['analysis']['training'] == document('tables/input.json')['commit']
            and receipt['config_sha256'] == digest(DOCS/'config.json')
            and document('config.json')['plan_sha256'] == digest(DOCS.parent/'PLAN.md')
            and receipt['exit']['exit_code'] == 0 and 0 <= checks['max_abs_error'] <= 1e-12
            and sum(checks['counts'].values()) == checks['total'] == 11236, 'Run identity or CPU audit')
    for folder, hashes in [(CODE, receipt['analysis']['files']), (DOCS/'tables', receipt['hashes'])]:
        for name, expected in hashes.items():
            require(digest(folder/name) == expected, name)
    training = index('training.csv', 'name', 36)
    for seed, source, arm in product(SEEDS, 'HW', ARMS):
        streams = set()
        for label, switch in REGIMES.items():
            row = training[f'{seed}-{source}-{arm}-{label}',]
            require((row['method'], row['guard'], int(row['selected'])) == switch and row['exit_code'] == '0'
                    and row['steps'] == '612' and row['visits'] == '38560' and row['bn_updates'] == '4832'
                    and row['train_forward_micro'] == '9664' and row['flips'] == '0'
                    and float(row['max_abs_delta']) <= 1e-5, row['name'])
            streams.add(tuple(row[field] for field in ('initial', 'initial_rng', 'order', 'lr', 'final_rng')))
        require(len(streams) == 1, 'Paired training')
    print('Cloud CPU receipt:', checks['total'], 'checks, maximum absolute error:', checks['max_abs_error'])
    return receipt


def check_counts(cells):
    changes = index('switches.csv', 'n seed train arm pair rank', 144)
    for (size, seed, source, arm, pair, rank), row in changes.items():
        new, old = [cells[size, seed, source, arm, label, rank] for label in pair.split('-')]
        for column, increase, decrease in [('fp', 'fp_added', 'fp_corrected'), ('seen', 'seen_rescued', 'seen_lost'),
                                           ('held', 'held_rescued', 'held_lost')]:
            before, after = int(old[column]), int(new[column])
            both = after - int(row[increase])
            require(0 <= both == before-int(row[decrease]) and both <= min(before, after)
                    and before+after-both <= int(size), 'Transition: ' + pair)
            close(new['fpr_pct' if column == 'fp' else column + '_pct'], after*100/int(size))
    for (size, seed, source, arm, label, rank), row in cells.items():
        other = cells['989', seed, source, arm, label, rank]
        require(row['cal_n'] == '400' and 0 <= int(row['cal_fp']) < int(rank)
                and row['threshold'] == other['threshold'] and row['cal_fp'] == other['cal_fp'], 'Calibration')
        for field in ('fp', 'held', 'seen'):
            require(0 <= int(row[field])-int(other[field]) <= int(size)-989 and
                    int(row[field]) <= int(cells[size, seed, source, arm, label, '21'][field]), 'Nested decisions')


def rate(row, metric):
    label = metric.split(':')[-1]
    if metric.startswith(('0.05:', '0.01:')):
        return int(row['fp' if label == 'fpr' else label])*100/int(row['n'])
    return float(row[metric + '_pct'])


def check_deltas(cells, contrasts):
    for (size, pair, arm, source, metric), row in contrasts.items():
        rank = '5' if metric.startswith('0.01:') else '21'
        candidate, control = pair.split('-')
        estimates = []
        for seed in SEEDS:
            gains = []
            for model in (ARMS if arm == 'interaction' else (arm,)):
                values = []
                for direction in ('HW' if source == 'macro' else source):
                    new, old = [cells[size, seed, direction, model, label, rank] for label in (candidate, control)]
                    values.append(rate(new, metric) - rate(old, metric))
                gains.append(mean(values))
            estimates.append(gains[0] if len(gains) == 1 else gains[0]-gains[1])
            close(row[f'seeds_{seed}_pp'], estimates[-1])
        close(row['mean_pp'], mean(estimates))
        require(float(row['low_pp']) <= float(row['high_pp']), 'Interval order')
        for position, seed in enumerate(SEEDS):
            close(row[f'omit_{seed}_pp'], mean(estimates[:position] + estimates[position+1:]))


def verdict(contrasts, recorded):
    def delta(source, metric='0.05:fixed:held', pair=PAIRS[0], size='989', field='mean_pp'):
        return float(contrasts[size, pair, 'i1d1', source, metric][field])

    fixed = '0.05:fixed:fpr'
    matched = 'matched5:held'
    screen = dict(held_min=delta('macro') >= 2, lower_positive=delta('macro', field='low_pp') > 5e-13,
                  seen_min=delta('macro', '0.05:fixed:seen') >= -2,
                  positive_seeds=sum(delta('macro', field=f'seeds_{seed}_pp') > 5e-13 for seed in SEEDS) >= 2,
                  nested_nonnegative=delta('macro', size='993') >= -5e-13)
    for source in 'HW':
        screen[source + '_fixed_positive'] = delta(source) > 5e-13
        screen[source + '_matched_positive'] = delta(source, matched) > 5e-13
        screen[source + '_fpr_max'] = delta(source, fixed) <= .5
    guard = dict(primary_pass=all(screen.values()), W_fpr_lower_than_hard=delta('W', fixed, PAIRS[1]) < -5e-13,
                 H_matched_gain_over_D=screen['H_matched_positive'])
    require(recorded == dict(primary_checks=screen, primary_pass=all(screen.values()),
                             G_checks=guard, G_credit=all(guard.values())), 'Decision drift')
    print('Screen:', all(screen.values()), 'G credit:', all(guard.values()))
    print('Failed checks:', [key for key, passed in screen.items() if not passed])
    print('989 hard+G-D, fixed 5% macro held, pp [95%]:')
    for arm in (*ARMS, 'interaction'):
        row = contrasts['989', PAIRS[0], arm, 'macro', '0.05:fixed:held']
        print(arm, '%+.9f [%+.3f,%+.3f]' % tuple(float(row[key]) for key in ('mean_pp', 'low_pp', 'high_pp')))
    print('989 discrete, pp: pair / direction / actual FPR / seen / held [95%] / matched5 held')
    for pair, source in product(PAIRS, ('H', 'W', 'macro')):
        values = [delta(source, metric, pair) for metric in (fixed, '0.05:fixed:seen', '0.05:fixed:held')]
        values += [delta(source, pair=pair, field=field) for field in ('low_pp', 'high_pp')]
        print(pair, source, '%+.3f %+.3f %+.3f [%+.3f,%+.3f] %+.3f' % (*values, delta(source, matched, pair)))


def main():
    require(sys.argv[1:] in ([], ['--materials']), 'Unknown argument')
    inventory()
    if not sys.argv[1:]:
        receipt = check_receipts()
        cells = index('endpoints.csv', 'n seed train arm condition rank', 144)
        contrasts = index('paired.csv', 'n pair arm train metric', 864)
        check_counts(cells)
        check_deltas(cells, contrasts)
        verdict(contrasts, receipt['decision'])


if __name__ == '__main__':
    main()
