"""Resume the registered B4 sequence with one shared lock acquisition per worker."""

import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from b3_data import report
from b4_protocol import context
from readout import HELPER, read_json, require, sha


def worker(root, label, script, args=(), gpu=False, extractor=False):
    command = [sys.executable, '-u', str(Path(__file__).with_name(script)), str(root), *map(str, args)]
    if gpu:
        command = [sys.executable, str(HELPER), 'gpu-exec', '--', *command]
    source = 'frozen-extractor' if extractor else 'frozen-trainer'
    env = {**os.environ, 'PYTHONPATH': str((root / source).resolve()),
           'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': ''}
    path = root / 'logs' / f'{label}.log'
    started = perf_counter()
    with path.open('a') as log:
        log.write('\n--- invocation ---\n')
        log.flush()
        result = subprocess.run(command, env=env, stdout=log, stderr=log)
    log_text = path.read_text().rsplit('--- invocation ---', 1)[-1]
    match = re.search(r'GPU acquired (\S+) wait_s ([\d.]+)', log_text)
    receipt = dict(exit_code=result.returncode, wall_seconds=perf_counter()-started,
                   gpu_wait_seconds=float(match[2]) if match else None, gpu_uuid=match[1] if match else None)
    archive = root / 'logs' / f'{label}.json'
    history = read_json(archive)['invocations'] if archive.exists() else []
    report(archive, dict(invocations=[*history, receipt]))
    require(result.returncode == 0 and bool(match) == gpu, f'{label} failed: {path}')


def permutation(seed_position):
    base = [('H', 'i1d1', 'D'), ('W', 'i1d0', 'M'), ('H', 'i1d0', 'D'), ('W', 'i1d1', 'M'),
            ('H', 'i1d1', 'M'), ('W', 'i1d0', 'D'), ('H', 'i1d0', 'M'), ('W', 'i1d1', 'D')]
    index = seed_position % len(base)
    order = base[index:] + base[:index]
    return order if seed_position % 2 == 0 else order[::-1]


def check_endpoint(root, key, name):
    endpoint = root / 'models' / name
    receipt = read_json(endpoint / 'complete.json')
    require(all(receipt[field] == value for field, value in key.items()) and
            sha(endpoint / 'latest.pt') == receipt['checkpoint_sha256'] and
            sha(endpoint / 'scores.npz') == receipt['scores_sha256'], f'Existing endpoint identity: {name}')
    return receipt


def main(root):
    cfg, key = context(root)
    (root / 'logs').mkdir(exist_ok=True)
    require(sha(HELPER) == cfg['helper_sha256'], 'GPU helper digest')
    if not (root / 'view-plan.json').is_file():
        context(root, cfg['b_allowance_bytes'])
        worker(root, 'view-plan', 'b4_views.py', ['index'], extractor=True)
    plan = read_json(root / 'view-plan.json')
    require(all(plan[field] == value for field, value in key.items()), 'View plan identity')
    if not (root / 'views.json').is_file():
        for number in range(plan['chunks']):
            context(root)
            directory = root / 'chunks' / f'{number:04}'
            if not (directory / 'complete.json').is_file():
                if not (directory / 'prepared.json').is_file():
                    worker(root, f'prepare-{number:04}', 'b4_views.py', ['prepare', number], extractor=True)
                worker(root, f'encode-{number:04}', 'b4_views.py', ['encode', number], gpu=True, extractor=True)
            committed = read_json(directory / 'complete.json')
            require(all(committed[field] == value for field, value in key.items()) and
                    sha(directory / 'short.pt') == committed['short_sha256'], 'Short block acknowledgement')
            (directory / 'rgb.pt').unlink(missing_ok=True)
        worker(root, 'view-assemble', 'b4_views.py', ['assemble'], extractor=True)
    views = read_json(root / 'views.json')
    require(all(views[field] == value for field, value in key.items()) and
            sha(root / 'short.pt') == views['sha256'], 'Assembled short view acknowledgement')
    for arm in cfg['arms']:
        historical = root / f'historical-{arm}.json'
        if not historical.is_file():
            worker(root, f'historical-{arm}', 'b4_train.py', ['historical', arm], gpu=True)
        status = read_json(historical)
        require(all(status[field] == value for field, value in key.items()) and
                status['max_abs_delta'] <= 1e-5 and status['threshold_changes'] == 0, 'Historical endpoint replay')
    for index, seed in enumerate(cfg['seeds']):
        require(index == 0 or (root / 'first-block.json').is_file(), 'First engineering gate has not passed')
        for direction, arm, regime in permutation(index):
            context(root)
            name = f'{seed}-{direction}-{arm}-{regime}'
            if not (root / 'models' / name / 'complete.json').is_file():
                worker(root, f'train-{name}', 'b4_train.py', [seed, direction, arm, regime], gpu=True)
            check_endpoint(root, key, name)
        if index == 0 and not (root / 'first-block.json').is_file():
            worker(root, 'first-block', 'b4_evaluate.py', ['first'])
    worker(root, 'evaluation', 'b4_evaluate.py', ['final'])


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    try:
        main(directory)
    except Exception as error:
        report(directory / 'queue-exit.json', dict(exit_code=1, error=repr(error)))
        raise
    report(directory / 'queue-exit.json', dict(exit_code=0))
