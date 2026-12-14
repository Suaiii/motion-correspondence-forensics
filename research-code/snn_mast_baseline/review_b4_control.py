"""Read-only CPU review of the B4 archive and training schedules.

Run with assertions enabled. The companion review_b4_scores.py script
reconstructs estimates and decision criteria independently of the B code.
"""
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch

PROJECT = Path('/root/autodl-tmp/cvpr27')
AB = PROJECT / 'runs/snn_ab_20261213_v1'
B = AB / 'opt_b/b4_cross_render_v1'
DOC = B / 'research/records/2026-12-04-snn-propagation/optimization-b'
PANEL = AB / 'checks/b_readout_panels_20261213_v1'
CACHE = PROJECT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
EXPORT = B / 'export-5b63131/evidence'
HASHES = {
    'B4_RECEIPT.json': '6ce03ffaae3597427b3e8058f3a0b6880165b8b6e0e85c0db239659348e9a8d5',
    'B4_989_PER_SEED.csv': 'fad3eae22bea9a72a33870a33f669494edb8382966c4d3723c80e486ec950611',
    'B4_993_PER_SEED.csv': '02ef0c85a58fa01ac9428478911c90ab5d890447f6a22dab04d92776ad72183f',
}
ROLES = ['real', 'HunyuanVideo', 'Wan2.1']
TRAIN = {'H': ROLES[1], 'W': ROLES[2]}
TARGET = {'H': 'hunyuan', 'W': 'wan'}
CROSS = {'H': 'wan', 'W': 'hunyuan'}
CELLS = list(product('HW', ['i1d1', 'i1d0'], 'DM'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(2**20), b''):
            h.update(piece)
    return h.hexdigest()


def load(path, digest=None):
    if digest:
        assert sha(path) == digest, path
    return json.loads(path.read_text())


def context():
    for f, expected in HASHES.items():
        assert sha(EXPORT / f) == expected, f
    receipt = load(EXPORT / 'B4_RECEIPT.json')
    config = load(DOC / 'B4_CONFIG.json', '131140ff005b8bb8a7f1f6893de21e992f2aba83a8d6a30a81022d19a5957089')
    cfg = load(DOC / 'B4_CONTRACT.json', '2ca1196fc5fd99aac262efe2cc261ba0b26394b3af65a29780eb2a5b0474b1aa')
    assert receipt['panel'] == cfg['source_index'] and receipt['seeds'] == cfg['seeds']
    assert receipt['training_commit'] == '0a20298a17680266670761209fa9b74624494adb'
    assert sha(CACHE) == config['cache_sha256']
    rows = torch.load(CACHE, mmap=True, weights_only=True, map_location='cpu')['rows']
    assert len(rows) == len({r['sample_id'] for r in rows}) == 4597
    cal = [i for i, r in enumerate(rows) if r['split'] == 'calibration']
    train = [i for i, r in enumerate(rows) if r['split'] == 'train']
    assert len(cal) == 400 and all(rows[i]['archive_role'] == 'real' for i in cal)
    assert len(train) == 1197
    layouts = {}
    for panel, meta in cfg['source_index'].items():
        p = PANEL / meta['file']
        assert sha(p) == meta['sha256']
        ids = np.load(p, allow_pickle=False)
        assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest() == meta['le_i64']
        groups = {}
        for i in ids:
            r = rows[i]
            assert r['split'] == 'development_test'
            group = groups.setdefault(r['ancestor_id'], {})
            assert r['archive_role'] not in group
            group[r['archive_role']] = int(i)
        assert len(groups) == int(panel) and len(ids) == 3 * int(panel)
        layouts[panel] = np.array([[groups[g][role] for role in ROLES] for g in sorted(groups)])
    assert set(map(tuple, layouts['989'])) < set(map(tuple, layouts['993']))
    dev = np.sort(layouts['993'].flatten())
    for field in ['ancestor_id', 'expected_sha256']:
        seen = set()
        for subset in [train, cal, dev]:
            keys = {rows[i][field] for i in subset}
            assert not keys.intersection(seen)
            seen.update(keys)
    for i in [*train, *cal, *dev]:
        r = rows[i]
        assert r['label'] == int(r['archive_role'] != 'real')
    assert len({rows[i]['ancestor_id'] for i in cal}) == 400
    return cfg, receipt, rows, np.array(cal), dev, layouts


def files_check():
    cfg, r, rows, cal, dev, _ = context()
    assert load(B/'queue-exit.json')['exit_code'] == 0
    assert (B/'verification-exit.txt').read_text().strip() == 'complete 0'
    for name, h in r['cloud_sha256'].items():
        assert sha(B/name) == h, name
    assert sha(B/'verification-d2ea04a/verified.json') == r['verify_sha256']
    views = load(B/'views.json')
    assert sha(B/'short.pt') == views['sha256']
    training = {i for i, row in enumerate(rows) if row['split'] == 'train'}
    all_rows = training | set(cal) | set(dev)
    assert len(views['rows']) == len(all_rows) == 4576
    assert set(e['row'] for e in views['rows']) == all_rows
    for e in views['rows']:
        row = rows[e['row']]
        assert all(e[a] == row[b] for a, b in [
            ('sample_id','sample_id'), ('ancestor_id','ancestor_id'), ('media_sha256','expected_sha256'),
            ('native_pts','dense_pts'), ('label','label'), ('role','archive_role'), ('split','split')])
        assert e['pixel_max'] > 0 and e['feature_max'] > 0 and e['square_edge'] >= 320
    count = Counter()
    assert len(r['models']) == cfg['models'] == 112
    for seed in cfg['seeds']:
        initial = set()
        real_visits = set()
        paired = {}
        for d, arm, strategy in CELLS:
            name = f'{seed}-{d}-{arm}-{strategy}'
            folder = B / 'models' / name
            rec = r['models'][name]
            m = load(folder / 'complete.json', rec['receipt_sha256'])
            assert all(rec[k] == v for k, v in m.items())
            assert m['commit'] == r['training_commit'] and m['config_sha256'] == r['config_sha256']
            assert (m['seed'], m['direction'], m['arm'], m['regime']) == (seed, d, arm, strategy)
            assert m['steps'] == 612 and m['visits'] == 38560
            assert m['short_visits'] == (19280 if strategy == 'M' else 0)
            assert m['prediction_max_abs_delta'] == m['threshold_changes'] == 0
            assert sha(folder / 'latest.pt') == m['checkpoint_sha256'], name
            assert sha(folder / 'scores.npz') == m['scores_sha256'], name
            assert m['short_sha256'] == views['sha256']
            plan = load(folder/'schedule.json')
            assert plan['order_sha256'] == m['order'] and plan['lr_sha256'] == m['lr']
            assert plan['lr_boundaries'] == [216,431]
            assert plan['view_order'] == m['view_order'] == (plan['views_sha256'] if strategy=='M' else 'original-only')
            initial.add(m['initial_sha256'])
            visits = {int(i): n for i, n in plan['visits_by_row'].items()}
            changed = {int(i): n for i, n in plan['short_by_row'].items()}
            per_role = {}
            for role in ('real', TRAIN[d]):
                ids = sorted(i for i in training if rows[i]['archive_role'] == role)
                assert len(ids) == 399 and sum(visits[i] for i in ids) == 19280
                assert sum(changed.get(i,0) for i in ids) == (9640 if strategy == 'M' else 0)
                assert all(visits[i] in (48,49) for i in ids)
                per_role[role] = {rows[i]['ancestor_id'] for i in ids}
                if role == 'real':
                    real_visits.add(tuple(visits[i] for i in ids))
            assert len(visits) == 798 and per_role['real'] == per_role[TRAIN[d]]
            assert len(per_role['real']) == 399
            if strategy == 'M':
                assert set(changed) == set(visits) and all(abs(2*changed[i]-n) <= 1 for i,n in visits.items())
            else:
                assert not changed
            key = m['order'], m['lr'], visits
            assert paired.setdefault(d, key) == key
            assert paired.setdefault((d,strategy), (m['view_order'],changed)) == (m['view_order'],changed)
            count.update(models=1, updates=m['steps'], visits=m['visits'],
                         short_visits=m['short_visits'], gpu_seconds=m['service_seconds'])
        assert len(initial) == len(real_visits) == 1
    return dict(exports=HASHES, result=r['cloud_sha256']['result.json'], b_commit='61e526308de9b50d917def11f9ef1aaa99cb348d',
                verified_input_rows=len(all_rows), seeds=cfg['seeds'], total=dict(count), pass_checks=True)


if __name__ == '__main__':
    print(json.dumps(files_check(), allow_nan=False))
