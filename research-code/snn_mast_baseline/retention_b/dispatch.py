"""Single authorized matrix. Each worker inherits the public lock for one model only."""

import fcntl
import os
import re
import subprocess
import sys
from time import perf_counter, time_ns

from retention import CELLS, HELPER, RUN, SOURCE, context, disk, preflight, read_json, require, sha
from b3_data import report
import torch


def locked(label, argument):
    disk()
    path = RUN/'logs'/(label+'.log')
    cmd = [sys.executable, '-B', str(HELPER), 'gpu-exec', '--', sys.executable, '-u', '-B',
           str(SOURCE/'train_cell.py'), argument]
    began = perf_counter()
    with path.open('a') as stream:
        stream.write('\n--- invocation ---\n')
        stream.flush()
        result = subprocess.run(cmd, stdout=stream, stderr=stream)
    text = path.read_text().rsplit('--- invocation ---', 1)[-1]
    match = re.search(r'GPU acquired \S+ wait_s ([\d.]+)', text)
    entry = dict(exit_code=result.returncode, wall_seconds=perf_counter()-began,
                 wait_seconds=float(match[1]) if match else None, free=disk())
    log = path.with_suffix('.json')
    report(log, (read_json(log) if log.exists() else []) + [entry])
    print(label, entry, flush=True)
    require(result.returncode == 0 and match, f'Failed: {label}, see {path.name}')


def validate(name, stamp):
    folder = RUN/'models'/name
    record = read_json(folder/'complete.json')
    require(record['name'] == name and all(record[key] == value for key, value in stamp.items()) and
            record['input_sha256'] == sha(RUN/'input.json') and record['steps'] == 612 and record['visits'] == 38560
            and record['flips'] == 0 and record['max_abs_delta'] <= 1e-5, name)
    for file, digest in record['files'].items():
        require(sha(folder/file) == digest, name + '/' + file)
    return sha(folder/'complete.json')


def queue():
    from test_retention import synthetic
    cfg, prior, stamp = context()
    require(not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized(), 'CPU launcher')
    for folder in ('models', 'logs'):
        (RUN/folder).mkdir(exist_ok=True)
    began = perf_counter()
    gate = preflight(cfg, prior, stamp)
    if (RUN/'input.json').exists():
        previous = read_json(RUN/'input.json')
        require(all(previous[key] == value for key, value in gate.items()), 'Preflight mismatch')
    else:
        report(RUN/'input.json', dict(**gate, seconds=perf_counter()-began, free=disk()))
    print('Input verified', gate['source_rows'], flush=True)
    if not (RUN/'cpu-test.json').exists():
        report(RUN/'cpu-test.json', dict(**stamp, **synthetic(torch.device('cpu'))))
    if not (RUN/'gpu-test.json').exists():
        locked('synthetic', 'synthetic')
    for device in ('cpu','gpu'):
        accepted = read_json(RUN/f'{device}-test.json')
        require(all(accepted[key] == value for key, value in stamp.items()) and len(accepted['cases']) == 9 and
                max(accepted['maximum'].values()) <= 1e-10, 'Acceptance')
    models = {}
    for name in CELLS:
        if not (RUN/'models'/name/'complete.json').exists():
            print('Requesting', name, flush=True)
            locked(name, name)
        models[name] = validate(name, stamp)
        print('Verified', len(models), name, flush=True)
    report(RUN/'matrix.json', dict(**stamp, models=models, free=disk(),
           inputs={file:sha(RUN/file) for file in ('input.json','cpu-test.json','gpu-test.json','snapshot.zip')},
           workers={label:read_json(RUN/'logs'/(label+'.json')) for label in ['synthetic', *CELLS]}))


if __name__ == '__main__':
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = RUN/'queue-exit.json'
        if path.exists():
            require(sys.argv[1:] == ['resume'] and read_json(path)['exit_code'] != 0, 'Closed queue')
            path.rename(RUN/f'previous-exit-{time_ns()}.json')
        started = perf_counter()
        try:
            queue()
        except BaseException as error:
            report(path, dict(exit_code=1, error=repr(error), wall_seconds=perf_counter()-started))
            raise
        report(path, dict(exit_code=0, matrix_sha256=sha(RUN/'matrix.json'), wall_seconds=perf_counter()-started))
