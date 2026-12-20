"""Run B3 with the public one-model GPU lock and durable stage receipts."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from b3_data import context
from p08_overnight import report
from readout import HELPER, load_config, read_json, require, sha
from b3_data import DOCS


def launch(root, label, script, arguments, gpu=False):
    scripts = Path(__file__).resolve().parent
    command = [sys.executable, '-u', str(scripts / script), str(root), *map(str, arguments)]
    if gpu:
        command = [sys.executable, str(HELPER), 'gpu-exec', '--', *command]
    started = perf_counter()
    log = root / f'{label}.log'
    source = root / ('frozen-extractor' if script == 'b3_data.py' else 'frozen-trainer')
    env = {**os.environ, 'PYTHONPATH': str(source.resolve())}
    with log.open('a') as stream:
        stream.write(f'\n--- {label} invocation ---\n')
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=stream, env=env)
    text = log.read_text().rsplit(f'--- {label} invocation ---', 1)[-1]
    acquired = re.search(r'GPU acquired (\S+) wait_s ([\d.]+)', text)
    status = dict(exit_code=result.returncode, wall_seconds=perf_counter() - started,
                  gpu_wait_seconds=float(acquired[2]) if acquired else None, gpu_uuid=acquired[1] if acquired else None)
    report(root / f'{label}.exit.json', status)
    require(result.returncode == 0 and bool(acquired) == gpu, f'{label} failed: {log}')


def main(root, phase):
    cfg, key = context(root)
    helper = load_config(root / DOCS / 'B1_PANELS_CONFIG.json')['shared_tool_sha256']
    require(sha(HELPER) == helper, 'GPU helper identity')
    seed = cfg['seeds'][0]
    if phase == 'first':
        if not (root / 'prepared.json').exists():
            launch(root, 'prepare', 'b3_data.py', ['prepare'])
        if not (root / 'cache.json').exists():
            launch(root, 'encode', 'b3_data.py', ['encode'], gpu=True)
        seeds = [seed]
    else:
        accepted = read_json(root / 'first-pair.json')
        require(all(accepted[field] == value for field, value in key.items()), 'First-pair receipt identity')
        for arm in cfg['arms']:
            require(sha(root / f'{seed}-{arm}/complete.json') == accepted['arms'][arm], 'First-pair arm receipt identity')
        seeds = cfg['seeds'][1:]
    for seed in seeds:
        arms = cfg['arms'] if cfg['seeds'].index(seed) % 2 == 0 else cfg['arms'][::-1]
        for arm in arms:
            context(root)
            launch(root, f'train-{seed}-{arm}', 'b3_train.py', [seed, arm], gpu=True)
    if phase == 'first':
        arms = {arm: root / f'{seeds[0]}-{arm}/complete.json' for arm in cfg['arms']}
        receipts = [read_json(path) for path in arms.values()]
        require(all(item['checkpoint_roundtrip'] and item['old_replay_max_abs_delta'] <= 1e-5
                    and item['endpoint_replay_max_abs_delta'] == 0 for item in receipts), 'First-pair numerical replay')
        require(len({(item['order'], item['lrs'], item['visits']) for item in receipts}) == 1, 'First-pair arm schedule differs')
        report(root / 'first-pair.json', dict(**key, arms={arm: sha(path) for arm, path in arms.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase', choices=('first', 'rest'))
    args = parser.parse_args()
    try:
        main(args.root, args.phase)
    except Exception as error:
        report(args.root / f'{args.phase}.exit.json', dict(exit_code=1, error=repr(error)))
        raise
    report(args.root / f'{args.phase}.exit.json', dict(exit_code=0))
