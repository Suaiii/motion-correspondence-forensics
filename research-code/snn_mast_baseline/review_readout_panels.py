"""Freeze B's nested development panels and verify existing O, CPU only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path('runs/snn_ab_20261213_v1')
PRIOR = BASE / 'checks/dev996_20261213_v1'
B = BASE / 'opt_b/b1_dev996_20261213_v2'
CACHE = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
DEV = 'development_test'


def require(condition, name):
    if not condition:
        raise ValueError(name)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def checked(path, expected):
    require(digest(path) == expected, str(path))
    return path


def read(path, expected):
    return json.loads(checked(path, expected).read_text())


def panels(cfg, dest):
    rows = torch.load(checked(CACHE / 'dense.pt', cfg['cache_sha256']), weights_only=True,
                      map_location='cpu', mmap=True)['rows']
    mapping = {r['sample_id']: i for i, r in enumerate(rows)}
    valid = [r for r in map(json.loads, checked(CACHE / 'qualification.jsonl', cfg['qualification']).read_text().splitlines()) if r['eligible']]
    require(len(rows) == len(mapping) == len(valid) == len({r['sample_id'] for r in valid}) == 4597, 'row identity')
    for row in valid:
        require(all(row[k] == v for k, v in rows[mapping[row['sample_id']]].items()), 'metadata join')
    ids = np.load(checked(PRIOR / 'dev_indices.npy', cfg['input_index']), allow_pickle=False)
    require(hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest() == cfg['dev_indices_le_i64'], 'index')
    original = np.array([i for i, r in enumerate(rows) if r['split'] == DEV])
    require(len(original) == 3000 and set(ids) <= set(original) and np.all(np.diff(ids) > 0), 'DEV996')
    report = read(B / 'content-screen.json', cfg['screen'])
    source = read(B / 'content-candidates.json', cfg['candidates'])
    require(report['screen_input_sha256'] == cfg['candidates'] and report['indices_le_i64'] == cfg['dev_indices_le_i64'], 'screen')
    require(sorted(x['number'] for x in report['confirmed_pairs']) == cfg['confirmed'] and
            sorted(map(int, report['uncertain_pairs'])) == cfg['uncertain'], 'candidate numbers')
    pairs = {x['number']: x for x in source['candidates']}
    require(len(pairs) == 59 and report['screen_exit'] == 0 and not report['readout_started'], 'screen status')
    def blocked(kind, split, role):
        left, right = set(), set()
        for n in cfg[kind]:
            pair = pairs[n]
            i, j = [mapping[k] for k in pair['samples']]
            require(pair['splits'] == [rows[i]['split'], rows[j]['split']] == [split, DEV] and j in ids, 'split')
            require(rows[i]['archive_role'] == rows[j]['archive_role'] == role, 'role')
            left.add(rows[i]['ancestor_id']); right.add(rows[j]['ancestor_id'])
        require(len(left) == 4, 'non-development ancestors')
        return right
    shared = blocked('confirmed', 'calibration', 'real')
    held = blocked('uncertain', 'train', 'HunyuanVideo')
    require(len(shared) == 3 and len(held) == 4 and not shared & held, 'overlap')
    layouts, evidence = {}, {}
    for n, rejected in [(996, set()), (cfg['sensitivity'], shared), (cfg['primary'], shared | held)]:
        chosen = np.array([i for i in ids if rows[i]['ancestor_id'] not in rejected], dtype='<i8')
        anc = sorted({rows[i]['ancestor_id'] for i in chosen})
        key = {(rows[i]['ancestor_id'], rows[i]['archive_role']): i for i in chosen}
        require(len(anc) == n and len(chosen) == len(key) == 3*n, 'triplet counts')
        grouped = np.array([[key[a, role] for a in anc] for role in ROLES])
        layouts[n] = np.searchsorted(original, grouped)
        require(np.array_equal(original[layouts[n]], grouped), 'global to local')
        if n == 996:
            continue
        path = dest / f'dev{n}_indices.npy'
        with path.open('xb') as f:
            np.save(f, chosen, allow_pickle=False)
        evidence[n] = dict(file=path.name, rows=len(chosen), sha256=digest(path),
                           le_i64=hashlib.sha256(chosen.tobytes()).hexdigest())
    require(set(layouts[989].ravel()) < set(layouts[993].ravel()) < set(layouts[996].ravel()), 'nesting')
    return original, layouts, evidence


def rates(x, cuts):
    neg = np.sort(x[0])
    def auc(v):
        return float((np.searchsorted(neg, v, 'left') + np.searchsorted(neg, v, 'right')).mean() / (2*len(neg)))
    result = {'auc_O': (auc(x[1])+auc(x[2]))/2}
    for alpha, cut in cuts.items():
        fpr, hu, wan = (x > cut).mean(1)
        for metric, v in [('fpr', fpr), ('HunyuanVideo', hu), ('Wan2.1', wan), ('macro', (hu+wan)/2)]:
            result[f'{alpha}_{metric}_O'] = float(v)
    return result


def main(path, commit):
    torch.set_num_threads(1)
    cfg = json.loads(path.read_text()); dest = Path(cfg['run'])
    require(path.resolve().parent == dest.resolve(), 'output')
    original, layouts, evidence = panels(cfg, dest)
    ref = read(PRIOR / 'result.json', '73cddf1daf799c5f913deb56c92237d9432da8dc06d8b9750f154457c1c52ed6')
    old = read(Path('runs/r016_overnight_assay_20261213_v1/clean-summary.json'), cfg['summary_sha256'])
    require(old['paired_seeds'] == cfg['seeds'] == ref['seeds'] and old['cache_sha256'] == cfg['cache_sha256'], 'provenance')
    table = {n: {} for n in layouts}; errors = []
    for arm, label in zip(cfg['arms'], ('snn', 'continuous')):
        data = {n: [] for n in layouts}
        for seed in cfg['seeds']:
            rec = old['matrix'][str(seed)][arm]['checkpoints'][str(cfg['step'])]
            f = Path(old['run']) / 'curves' / f'seed{seed}' / arm / 'update918/scores.npz'
            with np.load(checked(f, rec['scores_sha256']), allow_pickle=False) as z:
                require(np.array_equal(original, z['dev_indices']), 'score order')
                cal, dev = np.sort(z['calibration']), z['exact']
                require(cal.shape == (400,) and dev.shape == (3000,) and np.isfinite(cal).all() and np.isfinite(dev).all(), 'scores')
            cuts = {'0.05': cal[-21], '0.01': cal[-5]}
            require(all(v == rec['thresholds'][k]['threshold'] for k, v in cuts.items()), 'original threshold')
            for n, layout in layouts.items():
                data[n].append(rates(dev[layout], cuts))
        for n, samples in data.items():
            table[n][arm] = {k: float(np.mean([sample[k] for sample in samples])) for k in samples[0]}
        errors.extend(abs(ref['metrics'][k][label]['point']-v) for k, v in table[996][arm].items())
    require(max(errors) <= 1e-12, 'original DEV996')
    result = dict(run=cfg['run'], commit=commit, script_sha256=digest(Path(__file__)), config_sha256=digest(path),
                  indices=evidence, paired_seeds=cfg['seeds'], reference_max_error=max(errors), original=table)
    with (dest / 'reference.json').open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
