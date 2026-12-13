"""Independently replay the registered clean macro AUROC contrasts from sealed scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from verify_r016_overnight_training import digest, read, require


def weighted_auc(negative, positive, neg_group, pos_group, weights):
    order = np.argsort(negative, kind='stable')
    neg = negative[order]
    lo = np.searchsorted(neg, positive, side='left')
    hi = np.searchsorted(neg, positive, side='right')
    out = []
    for start in range(0, len(weights), 64):
        w = weights[start:start + 64]
        cum = np.pad(w[:, neg_group[order]].cumsum(axis=1), ((0, 0), (1, 0)))
        pos_w = w[:, pos_group]
        numerator = ((cum[:, lo] + cum[:, hi]) * pos_w).sum(axis=1)
        out.extend(numerator / (2 * cum[:, -1] * pos_w.sum(axis=1)))
    return np.asarray(out)


def replay(config, audit_path):
    cfg = read(config)
    audit = read(audit_path)
    require(audit['config_sha256'] == digest(config) and audit['complete_matrix'], 'Incomplete or foreign audit')
    spec = cfg['views']['exact']
    cache = Path(spec['path'])
    require(digest(cache) == spec['sha256'] == audit['exact_cache_sha256'], 'Cache identity')
    rows = torch.load(cache, mmap=True, map_location='cpu', weights_only=True)['rows']
    ids = np.array([i for i,r in enumerate(rows) if r['split'] == 'development_test'])
    dev = [rows[i] for i in ids]
    roles = np.array([r.get('archive_role') or r.get('generator') or 'real' for r in dev])
    ancestors, groups = np.unique([r['ancestor_id'] for r in dev], return_inverse=True)
    n = cfg['ancestors']['development_test']
    is_real = roles == 'real'
    positives = [roles == g for g in ('HunyuanVideo', 'Wan2.1')]
    require(len(ancestors) == n and all(np.array_equal(np.sort(groups[m]), np.arange(n))
            for m in [is_real, *positives]) and len(ids) == 3 * n, 'Invalid clean ancestor layout')
    seeds = cfg['seeds']; arms = cfg['arms']; steps = cfg['checkpoints']
    draws = cfg['bootstrap_draws']; seed = cfg['bootstrap_seed']
    weights = np.vstack([np.ones(n, dtype=np.int64), np.random.default_rng(seed).multinomial(n, [1/n] * n, draws)])
    seed_weights = np.random.default_rng(seed + 1).multinomial(len(seeds), [1/len(seeds)] * len(seeds), draws)
    values = {}
    for arm in arms:
        for step in steps:
            parts = []
            for s in seeds:
                stamp = Path(cfg['run']) / 'curves' / f'seed{s}' / arm / f'update{step}'
                receipt = audit['verified_receipt_hashes'][f'{s}/{arm}/{step}']
                require(digest(stamp / 'receipt.json') == receipt, f'Changed receipt: {stamp}')
                r = read(stamp / 'receipt.json')
                score_path = stamp / 'scores.npz'
                require(digest(score_path) == r['scores_sha256'], f'Changed scores: {stamp}')
                with np.load(score_path, allow_pickle=False) as scores:
                    v = scores['exact']
                    require(np.array_equal(scores['dev_indices'], ids) and np.isfinite(v).all(), f'Changed rows: {stamp}')
                x = np.mean([weighted_auc(v[is_real], v[m], groups[is_real], groups[m], weights)
                             for m in positives], axis=0)
                require(abs(x[0] - r['auroc']['macro']) < 1e-12, f'Sealed AUROC differs: {stamp}')
                parts.append(x)
            values[arm, step] = np.array(parts)

    def estimate(v):
        resampled = np.sum(v[:, 1:].T * seed_weights, axis=1) / len(seeds)
        fixed = np.mean(v[:, 1:], axis=0)
        return dict(point=float(v[:, 0].mean()), seed_and_ancestor_ci95=np.quantile(resampled, [.025, .975]).tolist(),
                    fixed_seed_ci95=np.quantile(fixed, [.025, .975]).tolist())

    result = {}
    s0, s1 = steps; a, b = arms
    for step in steps:
        x, y = values[a, step], values[b, step]
        result[str(step)] = {a: estimate(x), b: estimate(y), 'snn_minus_continuous': estimate(x - y)}
    x, y = values[a, s1] - values[a, s0], values[b, s1] - values[b, s0]
    result[f'{s1}_minus_{s0}'] = {a: estimate(x), b: estimate(y), 'gap_change': estimate(x - y)}
    return dict(config_sha256=digest(config), audit_sha256=digest(audit_path), bootstrap_draws=draws, estimates=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('audit', type=Path)
    args = p.parse_args()
    print(json.dumps(replay(args.config, args.audit), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
