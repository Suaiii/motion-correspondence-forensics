"""Frozen gate-map readout with exact ordered-cache and calibration checks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'

import numpy as np

SHARED = Path('runs/snn_ab_20261213_v1')
HELPER = SHARED / 'tools/snn_ab_shared.py'
SUMMARY = Path('runs/r016_overnight_assay_20261213_v1/clean-summary.json')
CACHE = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt')
HEADS = ('O', 'G', 'S', 'C')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else stream_sha(source)


def stream_sha(source):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(2**20), b''):
        digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def load_config(path):
    cfg = read_json(path)
    if 'base_config_sha256' in cfg:
        base = path.with_name('B1_DEV996_CONFIG.json')
        require(sha(base) == cfg['base_config_sha256'], 'Base configuration changed')
        cfg = {**read_json(base), **cfg}
    return cfg


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def design(features, head):
    blocks = [features['G']]
    if head in ('S', 'C'):
        blocks.append(features['quadrants' if head == 'S' else 'control'])
    return np.concatenate(blocks, axis=-1).reshape(len(blocks[0]), -1).astype(np.float64)


def with_bias(matrix):
    return np.column_stack((np.ones(len(matrix)), matrix))


def objective(matrix, label, coefficients, penalty, hessian=False):
    logits = matrix @ coefficients
    loss = np.mean(np.logaddexp(0, logits) - label * logits) + 0.5 * np.dot(penalty, coefficients**2)
    if not hessian:
        return loss
    positive = np.exp(-np.logaddexp(0, -logits))
    negative = np.exp(-np.logaddexp(0, logits))
    residual = np.where(label, -negative, positive)
    gradient = matrix.T @ residual / len(label) + penalty * coefficients
    curvature = matrix.T @ (matrix * (positive * negative)[:, None]) / len(label) + np.diag(penalty)
    return loss, gradient, curvature


def fit(matrix, label, cfg):
    start = time.monotonic()
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    keep = scale > cfg['constant_scale_floor']
    mean, scale = mean[keep], scale[keep]
    standardized = with_bias((matrix[:, keep] - mean) / scale)
    penalty = np.r_[0., np.full(len(mean), cfg['l2'])]
    coefficients = np.zeros(len(penalty))
    for step in range(cfg['max_newton_steps'] + 1):
        loss, gradient, curvature = objective(standardized, label, coefficients, penalty, hessian=True)
        error = float(np.linalg.norm(gradient, ord=np.inf))
        if error <= cfg['gradient_tolerance']:
            return (keep, mean, scale, coefficients), dict(iterations=step, gradient_inf=error,
                loss=float(loss), dropped=int(np.sum(~keep)), cpu_wall_seconds=time.monotonic() - start)
        require(step < cfg['max_newton_steps'], f'Newton failed to converge: step={step}, gradient={error}')
        direction = np.linalg.solve(curvature, gradient)
        for backtrack in range(cfg['max_backtracks']):
            fraction = 0.5**backtrack
            candidate = coefficients - fraction * direction
            if objective(standardized, label, candidate, penalty) <= loss - cfg['armijo'] * fraction * gradient.dot(direction):
                coefficients = candidate
                break
        else:
            raise ValueError(f'Line search failed: step={step}, gradient={error}')


def predict(model, matrix):
    keep, mean, scale, coefficients = model
    return with_bias((matrix[:, keep] - mean) / scale) @ coefficients


def require_content_isolation(rows):
    splits_by_digest = {}
    for row in rows:
        digest = row.get('expected_sha256')
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'Missing or invalid frozen media SHA-256')
        split = row['split']
        previous = splits_by_digest.setdefault(digest, split)
        require(previous == split, f'Frozen media SHA-256 shared across {previous} and {split}: {digest}')


def offsets(rows, cfg, validate_content=True):
    require(len(rows) == sum(cfg['rows'].values()), 'Unexpected frozen row count')
    require(len({row['sample_id'] for row in rows}) == len(rows), 'Duplicated cache sample ID')
    seen, indices, role_orders = set(), {}, {}
    for split, count in cfg['rows'].items():
        idx = np.array([i for i, row in enumerate(rows) if row['split'] == split])
        require(len(idx) == count, f'{split}: row count')
        ancestors = np.array([rows[i]['ancestor_id'] for i in idx])
        groups = np.unique(ancestors)
        require(len(groups) == cfg['ancestors'][split] and not seen.intersection(groups), f'{split}: ancestor isolation')
        seen.update(groups)
        roles = np.array([rows[i].get('archive_role') or rows[i].get('generator') or 'real' for i in idx])
        require(np.array_equal([rows[i]['label'] for i in idx], roles != 'real'), f'{split}: label mismatch')
        expected = cfg['roles'][:1] if split == 'calibration' else cfg['roles']
        require(set(roles) == set(expected), f'{split}: unexpected generator')
        order = []
        for role in expected:
            subset = np.flatnonzero(roles == role)
            sorted_rows = subset[np.argsort(ancestors[subset])]
            require(np.array_equal(ancestors[sorted_rows], groups), f'{split}: role pairing')
            order.append(sorted_rows)
        indices[split], role_orders[split] = idx, np.stack(order)
    if validate_content:
        require_content_isolation(rows)
    return indices, role_orders, np.array([rows[i]['label'] for i in indices['train']], dtype=bool)


def original(root, cfg, seed, arm, split, idx, checkpoint, suffix='', published_only=False):
    start = time.monotonic()
    log = root / f'{seed}-{arm}-{split}{suffix}.log'
    command = [sys.executable, str(HELPER), 'original', str(seed), arm, split]
    expected_path = SHARED / 'shared' / f'{seed}-{arm}-918-{split}'
    wait_log = ''
    if published_only:
        path = expected_path
        receipt = dict(read_json(path / 'ready.json'), status='hit')
    else:
        with log.open('w') as stderr:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=stderr, text=True)
        (root / f'{log.stem}.stdout').write_text(result.stdout)
        require(result.returncode == 0, f'{command}: exit {result.returncode}; {log}')
        receipt = json.loads(result.stdout.strip().splitlines()[-1])
        path = Path(receipt.pop('path'))
        wait_log = log.read_text()
    elapsed = time.monotonic() - start
    require(path.resolve() == expected_path.resolve(), 'Shared path mismatch')
    require(receipt['status'] in ('hit', 'created'), 'Unexpected publish status')
    key = dict(script=cfg['shared_tool_sha256'], summary=cfg['summary_sha256'], cache=cfg['cache_sha256'],
               checkpoint=checkpoint['checkpoint_sha256'], scores=checkpoint['scores_sha256'], seed=seed,
               arm=arm, split=split, step=cfg['step'], view='original', mask_seed=cfg['mask_seed'], n=len(idx))
    check_start = time.monotonic()
    archive = path / 'features.npz'
    ready = read_json(path / 'ready.json')
    require(ready == {field: receipt[field] for field in ('key', 'sha256', 'details')}, 'Published receipt mismatch')
    require(ready['key'] == key and ready['sha256'] == sha(archive), 'Shared file identity mismatch')
    with np.load(archive, allow_pickle=False) as data:
        arrays = {name: data[name] for name in ('indices', 'logits', 'G', 'quadrants', 'control', 'mask')}
    require(np.array_equal(arrays['indices'], idx), 'Frozen row order mismatch')
    for field, shape in [('logits', (len(idx),)), ('G', (len(idx), 8, 3)),
                         ('quadrants', (len(idx), 8, 4)), ('control', (len(idx), 8, 4))]:
        require(arrays[field].shape == shape and np.isfinite(arrays[field]).all(), f'Bad {field}')
    mask = arrays['mask']
    require(mask.dtype == np.int64 and mask.shape == (4, 49) and np.array_equal(np.sort(mask.ravel()), np.arange(196)), 'Bad mask')
    require(hashlib.sha256(mask.tobytes()).hexdigest() == ready['details']['mask_sha256'] == cfg['mask_sha256'], 'Mask identity mismatch')
    found = re.search(r'GPU acquired\s+\S+\s+wait_s\s+([\d.]+)', wait_log)
    created = receipt['status'] == 'created'
    require(bool(found) == created, 'GPU wait log inconsistent with publish status')
    wait = float(found[1]) if found else None
    service = ready['details']['gpu_seconds'] if created else 0.
    receipt.update(path=str(path), gpu_wait_seconds=wait, gpu_service_seconds=service,
                   other_call_seconds=max(0., elapsed - (wait or 0.) - service), call_seconds=elapsed,
                   verification_io_seconds=time.monotonic() - check_start, free_bytes=shutil.disk_usage(root).free,
                   stdout_exit=None if published_only else result.returncode)
    return arrays, receipt


def cutoff(cal, alpha):
    return np.sort(cal)[::-1][round(len(cal) * alpha)]


def decisions(scores, threshold):
    return (scores > threshold).mean(axis=1)


def arm_run(root, cfg, summary, seed, arm, identities, commit, config_sha, smoke, keep=None):
    idx, orders, train_y = identities
    start = time.monotonic()
    checkpoint = summary['matrix'][str(seed)][arm]['checkpoints']['918']
    stamp = Path(summary['run']) / 'curves' / f'seed{seed}' / arm / 'update918' / 'scores.npz'
    require(sha(stamp) == checkpoint['scores_sha256'], 'Archived reference changed')
    files, receipts, reuse = {}, {}, {}
    for split, indices in idx.items():
        files[split], receipts[split] = original(root, cfg, seed, arm, split, indices, checkpoint)
        if smoke:
            _, hit = original(root, cfg, seed, arm, split, indices, checkpoint, '-hit')
            require(hit['status'] == 'hit' and hit['sha256'] == receipts[split]['sha256'], 'Shared reuse verification failed')
            reuse[split] = hit
    ref_checks = {}
    with np.load(stamp, allow_pickle=False) as archive:
        require(np.array_equal(archive['dev_indices'], idx['development_test']), 'Archived development order mismatch')
        for split, reference in [('calibration', archive['calibration']), ('development_test', archive['exact'])]:
            observed = files[split]['logits']
            delta = float(np.max(np.abs(reference - observed)))
            require(delta <= 1e-5 and delta == receipts[split]['details']['max_abs_delta'], f'{split}: score replay')
            flips = {alpha: int(np.sum((reference > rec['threshold']) != (observed > rec['threshold'])))
                     for alpha, rec in checkpoint['thresholds'].items()}
            require(not any(flips.values()), f'{split}: archived threshold decisions differ')
            ref_checks[split] = dict(max_abs_delta=delta, changed_decisions=flips)
    require(receipts['train']['details']['max_abs_delta'] is None, 'Training must have no archived replay reference')
    cal, dev, fits, params, working_points = {}, {}, {}, {}, {}
    panels = keep if isinstance(keep, dict) else None
    legacy = None
    if keep is not None and seed in (101, 103):
        legacy_path = root.parent / 'b1_20261213_v1' / f'{seed}-{arm}.npz'
        legacy_entry = read_json(legacy_path.with_suffix('.json'))
        require(sha(legacy_path.with_suffix('.json')) == cfg['dev996']['legacy_receipts'][legacy_path.stem], 'Legacy receipt changed')
        require(sha(legacy_path) == legacy_entry['artifact_sha256'] and legacy_entry['replay'] == ref_checks
                and all(legacy_entry['shared'][split]['sha256'] == item['sha256'] for split, item in receipts.items()), 'Legacy inputs changed')
        with np.load(legacy_path, allow_pickle=False) as data:
            legacy = {key: data[key] for key in data.files}
        require(legacy['dev'].shape == (4, 3, 1000) and legacy['cal'].shape == (4, 400), 'Legacy prediction shape')
    for hi, head in enumerate(HEADS):
        if head == 'O':
            cal[head] = files['calibration']['logits'][orders['calibration'][0]].astype(np.float64)
            dev[head] = files['development_test']['logits'][orders['development_test']].astype(np.float64)
        else:
            train_matrix = design(files['train'], head)
            if legacy is None:
                model, fits[head] = fit(train_matrix, train_y, cfg)
            else:
                model = tuple(legacy[f'{head}_{field}'] for field in ('keep', 'mean', 'scale', 'coef'))
                selected, mean, scale, coefficients = model
                expected_scale = train_matrix.std(axis=0)
                require(np.array_equal(selected, expected_scale > cfg['constant_scale_floor'])
                        and np.allclose(scale, expected_scale[selected], rtol=1e-13, atol=1e-13)
                        and np.allclose(mean, train_matrix.mean(axis=0)[selected], rtol=1e-13, atol=1e-13), 'Legacy train scaling')
                matrix = with_bias((train_matrix[:, selected] - mean) / scale)
                _, gradient, _ = objective(matrix, train_y, coefficients, np.r_[0., np.full(len(mean), cfg['l2'])], hessian=True)
                error = float(np.linalg.norm(gradient, ord=np.inf))
                require(error <= cfg['gradient_tolerance'], 'Legacy gradient failed')
                fits[head] = dict(legacy_entry['convergence'][head], gradient_inf=error, cpu_wall_seconds=0., verified_legacy=True)
            for field, values in zip(('keep', 'mean', 'scale', 'coef'), model):
                params[f'{head}_{field}'] = values
            cal[head] = predict(model, design(files['calibration'], head))[orders['calibration'][0]]
            dev[head] = predict(model, design(files['development_test'], head))[orders['development_test']]
        working_points[head] = {}
        require(np.isfinite(cal[head]).all() and np.isfinite(dev[head]).all(), 'Nonfinite head scores')
        if legacy is not None:
            require(np.allclose(cal[head], legacy['cal'][hi], rtol=1e-13, atol=1e-13)
                    and np.allclose(dev[head], legacy['dev'][hi], rtol=1e-13, atol=1e-13), 'Legacy prediction or order mismatch')
        for alpha in cfg['alphas']:
            threshold = cutoff(cal[head], alpha)
            if head == 'O':
                archived = checkpoint['thresholds'][str(alpha)]
                if threshold != archived['threshold']:
                    require(abs(threshold - archived['threshold']) <= 1e-5, 'Replayed original cutoff drift')
                threshold = archived['threshold']
                require(np.array_equal(decisions(dev[head], threshold), [archived['fpr'], *[archived['recall'][role] for role in cfg['roles'][1:]]]), 'Original rates differ')
            calibration_rate = float(np.mean(cal[head] > threshold))
            require(calibration_rate <= alpha, 'Calibration violation')
            if legacy is not None:
                require(abs(threshold - legacy_entry['points'][head][str(alpha)]['threshold']) <= 1e-13, 'Legacy threshold drift')
                threshold = legacy_entry['points'][head][str(alpha)]['threshold']
                calibration_rate = float(np.mean(legacy['cal'][hi] > threshold))
                require(np.array_equal(legacy['dev'][hi] > threshold, dev[head] > threshold), 'Legacy development decision drift')
            def point(scores):
                rates = decisions(scores, threshold)
                return dict(threshold=float(threshold), calibration_fpr=calibration_rate, fpr=float(rates[0]),
                            hunyuan=float(rates[1]), wan=float(rates[2]), macro_recall=float(rates[1:].mean()))

            if panels is not None:
                working_points[head][str(alpha)] = {panel: point(dev[head][:, mask]) for panel, mask in panels.items()}
            else:
                working_points[head][str(alpha)] = point(dev[head] if keep is None else dev[head][:, keep])
    artifact = root / f'{seed}-{arm}.npz'
    temp = artifact.with_suffix('.tmp.npz')
    dev_array = np.stack([dev[h] for h in HEADS])
    scores = ({f'dev_{panel}': dev_array[:, :, mask] for panel, mask in panels.items()} if panels is not None
              else {'dev': dev_array if keep is None else dev_array[:, :, keep]})
    np.savez(temp, cal=np.stack([cal[h] for h in HEADS]), **scores, **params)
    temp.replace(artifact)
    entry = dict(seed=seed, arm=arm, commit=commit, config_sha256=config_sha, artifact_sha256=sha(artifact),
                 shared=receipts, first_pair_reuse=reuse, replay=ref_checks, convergence=fits, points=working_points,
                 legacy_verified=legacy is not None, development_groups={key: value.shape[-1] for key, value in scores.items()},
                 wall_seconds=time.monotonic() - start)
    write_json(artifact.with_suffix('.json'), entry)
    return entry


def run(config, root, commit, phase):
    import torch

    cfg = load_config(config)
    config_sha = sha(config)
    require(re.fullmatch('[a-f0-9]{40}', commit) and (root / 'commit').read_text().strip() == commit, 'Snapshot commit mismatch')
    require(root.resolve() == (SHARED / 'opt_b' / cfg['run']).resolve(), 'Unexpected output directory')
    require(shutil.disk_usage(root).free > 2 * 1024**3, 'Low disk space: stop and report')
    for path, field in [(HELPER, 'shared_tool_sha256'), (SUMMARY, 'summary_sha256'), (CACHE, 'cache_sha256')]:
        require(sha(path) == cfg[field], f'Frozen input identity: {path}')
    summary = read_json(SUMMARY)
    require(summary['paired_seeds'] == cfg['seeds'] and not summary['unresolved_pairs'] and summary['cache_sha256'] == cfg['cache_sha256'], 'Unexpected frozen study')
    torch.set_num_threads(2)
    frozen = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
    keep = None
    if 'panels' in cfg:
        from panels import derive

        identities, keep, _, panel_evidence = derive(frozen, cfg)
        if phase == 'first':
            checked = {}
            for seed in cfg['seeds']:
                for arm in cfg['arms']:
                    checkpoint = summary['matrix'][str(seed)][arm]['checkpoints']['918']
                    for split, indices in identities[0].items():
                        ready = SHARED / 'shared' / f'{seed}-{arm}-918-{split}' / 'ready.json'
                        if ready.is_file():
                            _, receipt = original(root, cfg, seed, arm, split, indices, checkpoint, published_only=True)
                            checked[f'{seed}/{arm}/{split}'] = receipt['sha256']
            inventory = {split: sum(key.endswith('/' + split) for key in checked) for split in identities[0]}
            require(inventory['train'] >= 5 and inventory['calibration'] >= 4 and inventory['development_test'] == 28, 'Shared baseline inventory')
            write_json(root / 'panel-audit.json', dict(commit=commit, config_sha256=config_sha, panels=panel_evidence,
                       matched_cache_rows=len(frozen['rows']), inventory=inventory, features=checked))
    elif 'dev996' in cfg:
        from dev996 import cohort

        screening = read_json(root / 'content-screen.json')
        require(screening['config_sha256'] == config_sha and screening['commit'] == commit
                and screening['status'] == 'clear', 'Content screening has not cleared this run')
        identities, keep, _ = cohort(frozen, cfg)
    else:
        identities = offsets(frozen['rows'], cfg)
    first = cfg['seeds'][0]
    if phase == 'rest':
        accepted = read_json(root / 'first-pair.json')
        require(accepted['commit'] == commit and accepted['config_sha256'] == config_sha and accepted['seed'] == first, 'First-pair identity')
        for arm in cfg['arms']:
            require(accepted['arms'][arm] == sha(root / f'{first}-{arm}.json'), 'Missing accepted first-pair arm')
    seeds = [first] if phase == 'first' else cfg['seeds'][1:]
    for seed in seeds:
        arms = cfg['arms'] if cfg['seeds'].index(seed) % 2 == 0 else cfg['arms'][::-1]
        for arm in arms:
            path = root / f'{seed}-{arm}.json'
            if path.exists():
                entry = read_json(path)
                require((entry['seed'], entry['arm'], entry['commit'], entry['config_sha256']) == (seed, arm, commit, config_sha)
                        and sha(path.with_suffix('.npz')) == entry['artifact_sha256'], 'Existing result mismatch')
            else:
                entry = arm_run(root, cfg, summary, seed, arm, identities, commit, config_sha, phase == 'first', keep)
            print(seed, arm, 'validated', round(entry['wall_seconds'], 2), flush=True)
    if phase == 'first':
        write_json(root / 'first-pair.json', dict(commit=commit, config_sha256=config_sha, seed=first,
                   arms={arm: sha(root / f'{first}-{arm}.json') for arm in cfg['arms']}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('commit')
    parser.add_argument('phase', choices=('first', 'rest'))
    args = parser.parse_args()
    marker = args.root / f'{args.phase}-exit.json'
    start = time.monotonic()
    try:
        run(args.config, args.root, args.commit, args.phase)
    except Exception as error:
        write_json(marker, dict(exit_code=1, error=str(error), wall_seconds=time.monotonic() - start))
        raise
    write_json(marker, dict(exit_code=0, wall_seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
