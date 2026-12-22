"""Check the published aggregates offline. Raw-score interval verification stays on the server."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


RECORDS = Path(__file__).resolve().parents[3] / 'research/records/2026-12-04-snn-propagation/optimization-b'
RECEIPT_SHA = 'd145df05c60696ee20b258bb381194167cd9be44fd297dadf0a8ca76611474a9'
SEEDS = ('101', '103', '107')
BITS = {'D': 4, 'random': 2, 'hard': 1}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_tables():
    receipt = (RECORDS / 'B10_RECEIPT.json').read_bytes()
    require(sha256(receipt).hexdigest() == RECEIPT_SHA, 'Receipt digest')
    record = json.loads(receipt)
    require(sha256((RECORDS / 'B10_CONFIG.json').read_bytes()).hexdigest() == record['config_sha256'], 'Config')
    tables = {}
    for filename, digest in record['export_sha256'].items():
        data = (RECORDS / filename).read_bytes()
        require(sha256(data).hexdigest() == digest, filename)
        tables[filename[4:-4]] = list(csv.DictReader(data.decode().splitlines()))
    return tables


def keyed(rows, columns):
    result = {tuple(row[key] for key in columns): row for row in rows}
    require(len(result) == len(rows), f'Duplicate key: {columns}')
    return result


def check_selection(tables, cells):
    selections = keyed(tables['SELECTION'], ('endpoint',))
    for (name,), row in selections.items():
        seed, source, arm, method = name.split('-')
        require(method in ('hard', 'random') and ('989', seed, source, arm, method) in cells, name)
        threshold = float(cells['989', seed, source, arm, 'D']['threshold_rank21'])
        require(int(row['unique']) + int(row['zero']) == int(row['available']) == 399, name)
        require(48 * int(row['exposed_48']) + 49 * int(row['exposed_49']) == 19280, name)
        require(int(row['selected']) == 1224, name)
        require(abs(1224 * float(row['top1_fraction']) - int(row['max_selected'])) <= 1e-12, name)
        for weight in ('all', 'selected', 'adjusted'):
            margin = float(row['logit_' + weight]) - threshold
            require(abs(margin - float(row['margin_' + weight])) <= 1e-12, (name, weight))
    for row in tables['OVERLAP']:
        first, second = row['first'], row['second']
        for group in ('top10', 'nonzero'):
            total = 20 if group == 'top10' else sum(int(selections[name,]['unique']) for name in (first, second))
            shared = int(row[group + '_shared'])
            require(abs(shared / (total - shared) - float(row[group + '_jaccard'])) <= 1e-12, (first, second))
        if row['axis'] == 'arm' and first.endswith('-random'):
            require(abs(float(row['frequency_overlap']) - 1) <= 1e-12 and int(row['top10_shared']) == 10,
                    (first, second))


def check_events(tables, cells):
    group = ('panel', 'source', 'arm', 'target', 'role')
    modes = keyed(tables['MODES'], (*group, 'unit'))
    repeats = keyed(tables['REPEATS'], (*group, 'event'))
    transfers = keyed(tables['TRANSFERS'], (*group, 'contrast'))
    for key, row in modes.items():
        panel, source, arm, target, role, unit = key
        if unit != 'events':
            continue
        prefix = key[:-1]
        field = role + {'0.05': '_rank21', '0.01': '_rank5'}[target]
        per_seed = [[int(modes[(*prefix, seed)][f'bits_{code:03b}']) for code in range(8)] for seed in SEEDS]
        require([sum(values) for values in zip(*per_seed)] == [int(row[f'bits_{code:03b}']) for code in range(8)], key)
        for seed, counts in zip(SEEDS, per_seed):
            require(sum(counts) == int(panel), key)
            for method, bit in BITS.items():
                hits = sum(counts[code] for code in range(8) if code & bit)
                require(hits == int(cells[panel, seed, source, arm, method][field]), (key, method, seed))
        for contrast in ('hard-D', 'random-D', 'hard-random'):
            transfer = transfers[(*prefix, contrast)]
            after, before = (BITS[name] for name in contrast.split('-'))
            for event, positive, negative in [('add', after, before), ('remove', before, after)]:
                codes = [code for code in range(8) if code & positive and not code & negative]
                changed = [sum(counts[code] for code in codes) for counts in per_seed]
                require(changed == [int(transfer[f'{event}_{seed}']) for seed in SEEDS], (key, contrast, event))
                frequency = [int(transfer[f'{event}_repeat_{num}']) for num in range(4)]
                total = sum(num * count for num, count in enumerate(frequency))
                require(sum(frequency) == int(panel) and total == sum(changed) == int(transfer[event]), key)
                if before == BITS['D']:
                    joint = repeats[(*prefix, event)]
                    matrix = [[int(joint[f'hard{hard}_random{random}']) for random in range(4)] for hard in range(4)]
                    marginal = matrix if after == BITS['hard'] else zip(*matrix)
                    require(list(map(sum, marginal)) == frequency, (key, contrast, 'joint'))
            require(int(transfer['add']) - int(transfer['remove']) == int(transfer['net']), (key, 'net'))
    return modes


def check_paired(tables, cells):
    paired = keyed(tables['PAIRED'], ('panel', 'contrast', 'arm', 'source', 'metric'))
    for key, row in paired.items():
        panel, contrast, arm, source, metric = key
        candidate, control = contrast.split('-')
        field = metric.replace(':recalibrated:', ':fixed:')
        sources = ('H', 'W') if source == 'macro' else (source,)
        models = {'i1d1': 1, 'i1d0': -1} if arm == 'interaction' else {arm: 1}
        estimates = {}
        for seed in SEEDS:
            deltas = []
            for model, sign in models.items():
                for direction in sources:
                    prefix = panel, seed, direction, model
                    delta = float(cells[(*prefix, candidate)][field]) - float(cells[(*prefix, control)][field])
                    deltas.append(sign * delta)
            estimates[seed] = sum(deltas) / len(sources)
        points = {'mean': mean(estimates.values())}
        for seed in SEEDS:
            points['seeds_' + seed] = estimates[seed]
            points['omit_' + seed] = mean(value for other, value in estimates.items() if other != seed)
        require(all(abs(value - float(row[column])) <= 1e-12 for column, value in points.items()), key)
    return paired


def main():
    tables = read_tables()
    cells = keyed(tables['ENDPOINTS'], ('panel', 'seed', 'source', 'arm', 'method'))
    check_selection(tables, cells)
    modes = check_events(tables, cells)
    paired = check_paired(tables, cells)
    print(f'OK: {len(tables)} CSV digests, {len(cells)} panel endpoints, {len(paired)} paired rows')
    for contrast in ('hard-random', 'hard-D', 'random-D'):
        prefix = ('989', contrast, 'i1d1', 'macro')
        fixed, matched = [float(paired[(*prefix, metric)]['mean']) * 100 for metric in ('0.05:fixed:held', 'matched5:held')]
        print(f'{contrast}: fixed {fixed:+.3f} pp, equal 5% {matched:+.3f} pp')
    for role in ('real', 'held'):
        row = modes['989', 'W', 'i1d1', '0.05', role, 'events']
        print('W', role, '000..111:', *(row[f'bits_{code:03b}'] for code in range(8)))


if __name__ == '__main__':
    main()
