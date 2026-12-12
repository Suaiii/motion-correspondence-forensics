"""Recompute clean evaluation metrics from sealed R-016 logits on the cloud CPU."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from verify_r016_overnight_training import digest, read, require


ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
ALPHAS = ('0.01', '0.05')


def auc(negative, positive):
    # Search both edges of each tied score to award half credit to ties.
    ordered = np.sort(negative)
    below = np.searchsorted(ordered, positive, side='left')
    below_or_equal = np.searchsorted(ordered, positive, side='right')
    return float((below + below_or_equal).sum() / (2 * len(negative) * len(positive)))


def audit(config, commit, require_full):
    torch.set_num_threads(2)
    cfg = read(config)
    config_sha = digest(config)
    run = Path(cfg['run'])
    spec = cfg['views']['exact']
    cache = Path(spec['path'])
    require(digest(cache) == spec['sha256'], 'Exact cache identity')
    rows = torch.load(cache, mmap=True, map_location='cpu', weights_only=True)['rows']
    ix = np.array([i for i, r in enumerate(rows) if r['split'] == 'development_test'])
    roles = np.array([rows[i].get('archive_role') or rows[i].get('generator') or 'real' for i in ix])
    labels = np.array([rows[i]['label'] for i in ix])
    counts = dict(Counter(roles.tolist()))
    groups = cfg['ancestors']['development_test']
    calibrations = cfg['rows']['calibration']
    require(counts == dict.fromkeys(ROLES, groups) and len(ix) == cfg['rows']['development_test']
            and np.array_equal(labels, roles != 'real'), 'Development role denominators or labels')
    masks = {g: roles == g for g in ROLES}
    verified, missing, worst = {}, [], 0.
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            for step in cfg['checkpoints']:
                key = f'{seed}/{arm}/{step}'
                stamp = run / 'curves' / f'seed{seed}' / arm / f'update{step}'
                path = stamp / 'receipt.json'
                if not path.is_file():
                    missing.append(key)
                    continue
                receipt = read(path)
                receipt_key = dict(run=cfg['run'], code_commit=commit, config_sha256=config_sha,
                                   cache_sha256=spec['sha256'], seed=seed, update=step, arm=arm, protocol='paired')
                logits = stamp / 'scores.npz'
                require(all(receipt[k] == v for k, v in receipt_key.items()) and digest(logits) == receipt['scores_sha256'],
                        f'{key}: receipt or score identity')
                with np.load(logits, allow_pickle=False) as f:
                    v, c = f['exact'], f['calibration']
                    require(np.array_equal(ix, f['dev_indices']) and v.shape == ix.shape and c.shape == (calibrations,)
                            and np.isfinite(v).all() and np.isfinite(c).all(), f'{key}: logit layout or values')
                scores = {g: auc(v[masks['real']], v[masks[g]]) for g in ROLES[1:]}
                scores['macro'] = sum(scores.values()) / len(ROLES[1:])
                for g, score in scores.items():
                    delta = abs(score - receipt['auroc'][g])
                    require(delta <= 1e-12, f'{key}/{g}: AUROC difference {delta}')
                    worst = max(worst, delta)
                require(set(receipt['thresholds']) == set(ALPHAS), f'{key}: operating points')
                sorted_cal = np.sort(c)
                for a in ALPHAS:
                    threshold = sorted_cal[math.ceil((1 - float(a)) * calibrations) - 1]
                    t = receipt['thresholds'][a]
                    measured = {g: float(np.count_nonzero(v[masks[g]] > threshold) / counts[g]) for g in ROLES}
                    require(t['threshold'] == threshold and t['calibration_fpr'] == float(np.count_nonzero(c > threshold) / calibrations)
                            and t['fpr'] == measured['real'] and t['recall'] == {g: measured[g] for g in ROLES[1:]},
                            f'{key}/{a}: threshold, FPR or recall mismatch')
                verified[key] = digest(path)
    require(verified and (not require_full or not missing), 'No receipts, or full matrix was requested and contains missing cells')
    return dict(run=str(run), code_commit=commit, config_sha256=config_sha, exact_cache_sha256=spec['sha256'],
                role_denominators=counts, calibration_rows=calibrations, auc_max_abs_delta=worst,
                complete_matrix=not missing, verified_receipt_hashes=verified, missing_cells=missing)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('commit')
    p.add_argument('--require-full', action='store_true', help='fail if any registered checkpoint is missing')
    a = p.parse_args()
    print(json.dumps(audit(a.config, a.commit, a.require_full), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
