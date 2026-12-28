"""CPU-only analysis of a complete, immutable retention B training matrix."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from retention import (CELLS, CONDITIONS, RUN, SEEDS, context, digest_stream, disk, encode, load_data,
                       preflight, read_json, require, schedule_for, sha)
from b3_data import tensor_sha
from dispatch import validate
from recheck import recheck, verify_decision
from screen import decision, panel, tables


CODE = Path(__file__).resolve().parent
SNAPSHOT = '60364107ac02fcd9ff5bb4ed3b499ef224df18ed486bc30995238c811e7c8d1e'
TRAINING = 'f0678ffcdd1d157044202b0a32094844af532ec5'
TIMES = ('prepare_seconds', 'train_seconds', 'checkpoint_seconds', 'inference_seconds', 'replay_seconds',
         'service_seconds', 'wait_seconds', 'wall_seconds')


def check_sources():
    require(RUN.name == TRAINING and sha(RUN/'snapshot.zip') == SNAPSHOT, 'Unregistered training snapshot')
    manifest = read_json(CODE/'analysis-manifest.json')
    require(CODE == RUN/('analysis-' + manifest['commit']) and manifest['training'] == TRAINING
            and set(manifest['files']) == {'screen.py', 'recheck.py', 'audit_run.py', 'test_screen.py'}
            and all(sha(CODE/name) == digest for name, digest in manifest['files'].items()), 'Analysis snapshot')
    finished = read_json(RUN/'queue-exit.json')
    require(finished['exit_code'] == int((RUN/'queue.rc').read_text()) == 0
            and finished['matrix_sha256'] == sha(RUN/'matrix.json'), 'Queue not closed cleanly')
    cfg, prior, stamp = context()
    require(cfg['bootstrap'] == {'seed':202612242, 'draws':4000, 'order':['ancestor', 'calibration', 'seed']},
            'Bootstrap protocol')
    matrix = read_json(RUN/'matrix.json')
    require(all(matrix[key] == value for key, value in stamp.items()) and set(matrix['models']) == set(CELLS)
            and set(matrix['inputs']) == {'input.json', 'cpu-test.json', 'gpu-test.json', 'snapshot.zip'}
            and all(sha(RUN/name) == digest for name, digest in matrix['inputs'].items()), 'Matrix drift')
    gate = read_json(RUN/'input.json')
    require(all(gate[key] == value for key, value in preflight(cfg, prior, stamp).items()), 'Source audit')
    for device in ('cpu', 'gpu'):
        test = read_json(RUN/f'{device}-test.json')
        require(all(test[key] == value for key, value in stamp.items()) and max(test['maximum'].values()) <= 1e-10
                and len(test['cases']) == 9 and test['checkpoint'] == list(CONDITIONS)
                and all([method, guard] == list(CONDITIONS[label]) and (value > 0) == guard
                        for _, _, label, method, guard, _, value in test['cases']), 'Synthetic gate')
    for label in ['synthetic', *CELLS]:
        logs = read_json(RUN/'logs'/(label + '.json'))
        require(logs == matrix['workers'][label] and logs[-1]['exit_code'] == 0, 'Worker receipt: ' + label)
    return manifest, finished, cfg, prior, stamp, matrix, gate


def check_model(name, gate, stamp, matrix, schedule, real):
    folder = RUN/'models'/name
    digest = validate(name, stamp)
    require(digest == matrix['models'][name], name + ': completion receipt')
    entry = read_json(folder/'complete.json')
    require(set(entry['files']) == {'latest.pt', 'scores.npz', 'trace.json', 'restart.json'}, name + ': files')
    state = torch.load(folder/'latest.pt', weights_only=True, map_location='cpu')
    start = read_json(folder/'restart.json')
    trace = read_json(folder/'trace.json')
    seed, source, arm, label = name.split('-')
    method, guard = CONDITIONS[label]
    identity = dict(**stamp, name=name, seed=int(seed), source=source, arm=arm, regime=label, method=method,
                    guard=guard, input_sha256=sha(RUN/'input.json'), initial=entry['initial'],
                    initial_rng=entry['initial_rng'], **gate['schedules'][seed + '-' + source])
    require(state['identity'] == identity and all(entry[key] == start[key] == value for key, value in identity.items())
            and entry['guard'] is guard and start['step'] == entry['restart_step'] == 4
            and start['rng'] == trace[0]['rng'], name + ': switch, input, schedule or restart')
    batches, rates = schedule
    require(trace == state['passes'] and entry['rng_history'] == [point['rng'] for point in trace]
            and [point['step'] for point in trace] == [4, 100, 200, 300, 400, 500, 600, 612], name + ': ledger')
    for point in trace:
        subset = batches[:point['step']]
        total, bce, ranking, penalty = point['losses']
        require(point['visits'] == sum(map(len, subset)) and point['micro'] == sum((len(item)+7)//8 for item in subset)
                and np.isfinite(point['losses']).all() and min(bce, ranking, penalty) >= 0
                and (method != 'D' or ranking == 0) and (guard or penalty == 0)
                and np.isclose(total, bce + .25*ranking + .25*penalty, rtol=2e-6, atol=1e-7), name + ': loss or steps')
    saved = {key: tensor_sha(value) for key, value in state['model'].items()}
    require(sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest() == state['model_hash']
            and digest_stream([state['cpu_rng'], *state['cuda_rng']]) == state['rng_hash'] == trace[-1]['rng']
            and state['next_batch'] is None and state['next_view'] is None, name + ': checkpoint hash')
    bn = {int(value) for key, value in state['model'].items() if key.endswith('num_batches_tracked')}
    updates = {int(item['step']) for item in state['optimizer']['state'].values()}
    require(updates == {612} and state['step'] == 612 and state['visits'] == 38560 and bn == {4832}
            and state['micro'] == entry['extra_forward_micro'] == entry['bn_updates'] == 4832
            and entry['train_forward_micro'] == 9664 and state['scheduler']['last_epoch'] == len(entry['boundaries'])
            and state['optimizer']['param_groups'][0]['lr'] == rates[-1], name + ': update budget')
    selected = state['selected']
    exposure = Counter(torch.cat(batches).tolist())
    require(entry['selected'] == sum(selected.values()) == (0 if method == 'D' else 1224)
            and len(selected) == entry['selected_unique'] and set(selected) <= real
            and all(0 < count <= exposure[row] for row, count in selected.items()), name + ': real-slot selection')
    workers = matrix['workers'][name]
    row = dict(name=name, method=method, guard=guard, selected=entry['selected'], distinct=len(selected),
               guard_active_at_checks=sum(point['losses'][3] > 0 for point in trace),
               wall_seconds=sum(item['wall_seconds'] for item in workers),
               wait_seconds=sum(item['wait_seconds'] or 0 for item in workers),
               launches=len(workers), restarts=len(entry['resumed']), exit_code=workers[-1]['exit_code'])
    for field in (*TIMES[:-2], 'steps', 'visits', 'train_forward_micro', 'extra_forward_micro', 'bn_updates',
                  'visits_per_second', 'inference_rate', 'peak_bytes', 'max_abs_delta', 'flips', 'initial',
                  'initial_rng', 'order', 'lr'):
        row[field] = entry[field]
    row.update(final_rng=state['rng_hash'], restart_sha256=start['sha256'], complete_sha256=digest,
               checkpoint_sha256=entry['files']['latest.pt'], scores_sha256=entry['files']['scores.npz'],
               min_free=min(entry['free'], *(point['free'] for point in trace)))
    return row, entry['thresholds'], entry['rng_history']


def audit(cfg, prior, gate, stamp, matrix):
    base, recipe, frozen, indices, layout, cal, dev = load_data(cfg, prior)
    train = set(indices['train'])
    real = {index for index in train if frozen['rows'][index]['label'] == 0}
    require(len(real) == 399 and len(cal) == 400 and len(dev) == 2979 and not train.intersection(cal)
            and not train.intersection(dev) and set(cal).isdisjoint(dev), 'Split overlap')
    layouts = {size:layout[str(size)] for size in cfg['panels']}
    require(all(axis.shape == (3, size) and np.unique(axis).size == 3*size for size, axis in layouts.items())
            and set(map(tuple, layouts[989].T)) < set(map(tuple, layouts[993].T)), 'Nested sources')
    schedules = {(str(seed), source): schedule_for(base, recipe, frozen['rows'], seed, source)[:2]
                 for seed in SEEDS for source in 'HW'}
    rows, thresholds, streams = [], {}, {}
    for name in CELLS:
        seed, source, arm, _ = name.split('-')
        row, thresholds[name], history = check_model(name, gate, stamp, matrix, schedules[seed, source], real)
        paired = (row['initial'], row['initial_rng'], row['order'], row['lr'], history)
        require(streams.setdefault((seed, source, arm), paired) == paired, 'Broken pairing: ' + name)
        rows.append(row)
    require(len(streams) == 12 and len(rows) == 36, 'Incomplete three-way pairs')
    return rows, thresholds, np.sort(cal), dev, layouts


def as_csv(rows):
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: format(value, '.14g') if isinstance(value, float) else value for key, value in row.items()})
    return output.getvalue().encode()


def main(verify):
    began = perf_counter()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(), 'CPU only')
    torch.set_num_threads(2)
    manifest, finished, cfg, prior, stamp, matrix, gate = check_sources()
    training, thresholds, cal, dev, layouts = audit(cfg, prior, gate, stamp, matrix)
    start = perf_counter()
    print('Verified 36 endpoints and 12 paired streams', flush=True)
    draws = cfg['bootstrap']['draws']
    rng = np.random.default_rng(cfg['bootstrap']['seed'])
    panels = {size:panel(RUN/'models', cal, dev, layouts[size], rng, draws) for size in cfg['panels']}
    for block in panels.values():
        require(all(block['cells'][name]['thresholds'] == thresholds[name] for name in CELLS), 'Frozen cutoff')
    gates = decision(panels)
    checking = perf_counter()
    checks = recheck(RUN/'models', cal, layouts, panels, draws)
    verify_decision(checks, panels, gates)
    require(checks.maximum <= 1e-12 and not torch.cuda.is_initialized(), 'CPU check')
    summary = dict(counts=dict(checks.counts), total=sum(checks.counts.values()), max_abs_error=checks.maximum)
    exports = {name:as_csv(rows) for name, rows in dict(tables(panels), **{'training.csv':training}).items()}
    exports.update({name:(RUN/name).read_bytes() for name in ('cpu-test.json', 'gpu-test.json', 'input.json')})
    identity = dict(analysis=manifest, **stamp, exit=finished, snapshot=SNAPSHOT, bootstrap=cfg['bootstrap'],
                    hashes={name:sha256(data).hexdigest() for name, data in exports.items()},
                    totals={field:sum(row[field] for row in training) for field in TIMES},
                    peak_bytes=max(row['peak_bytes'] for row in training), min_free=min(row['min_free'] for row in training),
                    synthetic=matrix['workers']['synthetic'], matrix_free=matrix['free'], checks=summary, decision=gates)
    folder = CODE/'tables'
    if verify:
        receipt = read_json(folder/'receipt.json')
        require(all(receipt[key] == value for key, value in identity.items()) and
                all(sha(folder/name) == digest for name, digest in identity['hashes'].items()), 'Export mismatch')
    else:
        folder.mkdir()
        for name, data in exports.items():
            (folder/name).write_bytes(data)
        time_cost = dict(audit=start-began, statistics=checking-start, crosscheck_and_export=perf_counter()-checking)
        (folder/'receipt.json').write_bytes(encode(dict(**identity, seconds=time_cost, free=disk())))
    print('CPU', 'verified' if verify else 'exported', sha(folder/'receipt.json'), summary, gates, flush=True)


if __name__ == '__main__':
    require(sys.argv[1:] in (['--verify'], ['--export']), 'Expected --export or --verify')
    main(sys.argv[1] == '--verify')
