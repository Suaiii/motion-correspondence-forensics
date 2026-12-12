"""Recompute the archived microdose anchors without decoding, inference, or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path, sha=None):
    if sha is not None and digest(path) != sha:
        raise ValueError(f'Unexpected archive digest: {path}')
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    a = p.parse_args()
    cfg, cfg_hash = load(a.config), digest(a.config)
    v3 = load(a.config.with_name(cfg['v3_config']), cfg['v3_config_sha256'])
    root = Path(cfg['output'])
    receipt = load(root / 'cohorts_receipt.json')
    if receipt['config_sha256'] != cfg_hash:
        raise ValueError('Frozen cohort uses a different configuration')
    manifest = load(root / 'cohorts.json', receipt['cohorts_sha256'])
    groups = {}
    for name in ('old_pilot', 'old_holdout'):
        original = cfg[name]
        archive = load(Path(original['path']), original['sha256'])
        group_rows = archive['rows']
        roles = ('real', 'HunyuanVideo', 'Wan2.1')
        n = {'old_pilot': 12, 'old_holdout': 100}[name]
        identities = [r['sample_id'] for r in group_rows]
        order_hash = hashlib.sha256(('\n'.join(identities) + '\n').encode()).hexdigest()
        if order_hash != receipt['ordered_sample_id_sha256'][name] or len(set(identities)) != 3*n or len(set(manifest['cohorts'][name])) != 3*n:
            raise ValueError(f'{name}: sample identity or order mismatch')
        if len({r['ancestor_id'] for r in group_rows}) != n:
            raise ValueError(f'{name}: ancestor denominator changed')
        for j in range(0, 3*n, 3):
            triplet = group_rows[j:j+3]
            if tuple(r['role'] for r in triplet) != roles or len({r['ancestor_id'] for r in triplet}) != 1:
                raise ValueError(f'{name}: inconsistent triplet')
        flips, errors = {}, {}
        for arm in ('i1d1', 'i1d0'):
            by_seed = flips[arm] = {}
            for seed in ('17', '29', '43'):
                scores = archive['scores'][seed][arm]
                base = archive['archive'][seed][arm]
                reference, zero, phase = (np.array(x) for x in (base['clean_archive'], scores['zero'], scores['phase_0.125']))
                if any(x.shape != (3*n,) or not np.isfinite(x).all() for x in (reference, zero, phase)):
                    raise ValueError(f'{name}: invalid logits for {seed}/{arm}')
                maximum = float(np.abs(zero-reference).max())
                if maximum > v3['zero_tolerance'] or any(np.any((zero>c)!=(reference>c)) for c in base['cuts'].values()):
                    raise ValueError(f'{name}: archived zero-dose replay differed for {seed}/{arm}')
                errors[f'{seed}/{arm}'] = maximum
                by_seed[seed] = {alpha:int(np.sum((zero>c)!=(phase>c))) for alpha,c in base['cuts'].items()}
        if name == 'old_holdout':
            for arm,want in {'i1d1':[10,3,14],'i1d0':[0,1,3]}.items():
                if [flips[arm][s]['0.05'] for s in ('17','29','43')] != want:
                    raise ValueError('Original flip anchors did not reproduce')
        groups[name] = dict(source_sha256=original['sha256'], sample_order_sha256=order_hash, ancestors=n,
                            max_zero_score_error=errors, phase_flips=flips)
    print(json.dumps(dict(config_sha256=cfg_hash, cohorts_sha256=receipt['cohorts_sha256'], mode='archived_cpu_recalculation',
                          live_replay_done=False, groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
