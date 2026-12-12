"""Audit immutable R-016 training receipts separately from the live trainer."""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def audit(config, code):
    cfg = read(config)
    root = Path(cfg['run'])
    base = dict(run=cfg['run'], code_commit=code, config_sha256=digest(config),
                cache_sha256=cfg['views']['exact']['sha256'], protocol='paired')
    marks = cfg['checkpoints']
    train_n, cal_n, dev_n = (cfg['rows'][k] for k in ('train', 'calibration', 'development_test'))
    batches = math.ceil(train_n / 64)
    per_epoch = batches * cfg['repeats_per_epoch']

    def learning_rate(epochs):
        return cfg['lr'] * (1 + math.cos(math.pi * epochs / cfg['epochs'])) / 2

    checked, common_dev = {}, None
    for pair_index, seed in enumerate(cfg['seeds']):
        checked[str(seed)] = pair = {}
        initializer, plans, starts = set(), set(), {}
        for arm in cfg['arms']:
            dest = root / 'curves' / f'seed{seed}' / arm
            key = dict(**base, seed=seed, arm=arm, atan_backward='triton' if arm == 'i1d1' else 'torch')
            arm_info = pair[arm] = dict(checkpoints={}, complete=False)
            for step in marks:
                stamp = dest / f'update{step}'
                path = stamp / 'receipt.json'
                if not path.exists():
                    continue
                r = read(path)
                require(all(r.get(k) == v for k, v in key.items()) and r['update'] == step, f'{stamp}: identity')
                for filename, expected in [('checkpoint.pt', r['checkpoint_sha256']), ('scores.npz', r['scores_sha256'])]:
                    require(digest(stamp / filename) == expected, f'{stamp}/{filename}: digest')
                visits = step * 64 - (batches * 64 - train_n) * (step // batches)
                require(r['visits'] == visits, f'{stamp}: effective batch or tail')
                require(math.isclose(r['next_lr'], learning_rate(step // per_epoch), rel_tol=1e-12), f'{stamp}: schedule')
                hist = r['history']
                expected_steps = sorted({1, *range(100, step, 100), *(u for u in marks if u <= step)})
                require([v['update'] for v in hist] == expected_steps, f'{stamp}: training history')
                require(all(math.isfinite(v['loss']) and math.isclose(v['lr'], learning_rate((v['update']-1) // per_epoch), rel_tol=1e-12) for v in hist), f'{stamp}: history schedule')
                with np.load(stamp / 'scores.npz') as f:
                    cal, dev, ids = (f[k] for k in ('calibration', 'exact', 'dev_indices'))
                    require(cal.shape == (cal_n,) and dev.shape == (dev_n,) and ids.shape == (dev_n,), f'{stamp}: denominators')
                    require(np.isfinite(cal).all() and np.isfinite(dev).all() and len(np.unique(ids)) == dev_n, f'{stamp}: score or row validity')
                    if common_dev is None:
                        common_dev = ids.copy()
                    require(np.array_equal(ids, common_dev), f'{stamp}: development order')
                    for a, t in r['thresholds'].items():
                        target = float(a)
                        cut = float(np.sort(cal)[math.ceil((1-target)*cal_n)-1])
                        require(t['threshold'] == cut and t['calibration_fpr'] == float((cal > cut).mean()) <= target, f'{stamp}: calibration')
                    require(set(r['thresholds']) == {'0.01', '0.05'}, f'{stamp}: missing operating point')
                initializer.add(r['initial_sha256'])
                starts[arm] = datetime.fromisoformat(r['started_at'])
                arm_info['checkpoints'][str(step)] = digest(path)
            terminal = dest / 'complete.json'
            if not terminal.exists():
                continue
            done, progress = read(terminal), read(dest / 'progress.json')
            require(all(done.get(k) == v for k, v in key.items()) and done['exit_code'] == 0, f'{dest}: completion identity')
            require(done['stop'] == marks[-1] and set(arm_info['checkpoints']) == set(map(str, marks))
                    and done['receipts'] == arm_info['checkpoints'], f'{dest}: incomplete seal')
            plan = progress['plan']
            require(plan['endpoint'] == done['stop'] and plan['full_updates'] == per_epoch*cfg['epochs']
                    and done['next']['sha256'] == plan['next_batch_sha256'], f'{dest}: sampler endpoint')
            plans.add(plan['train_order_sha256'])
            arm_info.update(complete=True, completion_sha256=digest(terminal), train_seconds=done['train_seconds'],
                            videos_per_second=done['videos_per_second'], peak_allocated_bytes=done['peak_allocated_bytes'])
        require(len(initializer) <= 1 and len(plans) <= 1, f'seed {seed}: shared initialization or sampler differs')
        if len(starts) == 2:
            expected = cfg['arms'][::(-1 if pair_index % 2 else 1)]
            require(sorted(starts, key=starts.get) == expected, f'seed {seed}: arm order')
    ready = [int(s) for s, pair in checked.items() if all(a['complete'] for a in pair.values())]
    return dict(**base, complete_pairs=ready, missing_pairs=[s for s in cfg['seeds'] if s not in ready], matrix=checked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('code')
    args = p.parse_args()
    print(json.dumps(audit(args.config, args.code), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
