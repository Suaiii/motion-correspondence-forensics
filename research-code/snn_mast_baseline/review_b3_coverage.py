"""Read-only B3 audit. Run with the project Python on the training host."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def measured(x, calibration):
    m = {}
    for p, rank in [('0.05', 21), ('0.01', 5)]:
        v = (x > np.sort(calibration)[-rank]).mean(axis=0)
        for key, val in zip(('fpr', 'hunyuan', 'wan', 'macro'), [*v, v[1:].mean()]):
            m[p + ':fixed:' + key] = float(val)
    real = np.sort(x[:, 0])
    quota = len(real) * .05
    edge = real[-int(np.ceil(quota))]
    alpha = (quota - np.sum(real > edge)) / np.sum(real == edge)
    assert 0 <= alpha <= 1
    for i, role in enumerate(['hunyuan', 'wan'], 1):
        v = x[:, i]
        ranks = np.searchsorted(real, v, 'left') + np.searchsorted(real, v, 'right')
        m['auroc:' + role] = float(ranks.mean() / (2 * len(real)))
        m['matched5:' + role] = float(((v > edge).sum() + alpha * (v == edge).sum()) / len(v))
    for a in ('auroc', 'matched5'):
        m[a + ':macro'] = (m[a + ':hunyuan'] + m[a + ':wan']) / 2
    return m


def audit():
    runs = Path('/root/autodl-tmp/cvpr27/runs')
    ab = runs / 'snn_ab_20261213_v1'
    b = ab / 'opt_b/b3_coverage_484_v2'
    ref = ab / 'checks/b_readout_panels_20261213_v1'
    ov = runs / 'r016_overnight_20261213_v1/curves'
    receipt = b / 'handoff-b0c5584/receipt.json'
    cache = runs / 'r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    assert digest(receipt) == 'e49c0c598718bbfa69701120615102b4465f0ec89a43c5397b95fbf9556221a3'
    assert digest(cache) == 'bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7'
    j = json.loads(receipt.read_text())
    rows = torch.load(cache, weights_only=True, map_location='cpu', mmap=True)['rows']
    roles = ('real', 'HunyuanVideo', 'Wan2.1')
    err, out, panels, tim, orders = [], {}, {}, [], {}
    dev = {i for i, row in enumerate(rows) if row['split'] == 'development_test'}
    for n in ('989', '993'):
        f = ref / j['cohorts'][n]['file']
        assert digest(f) == j['cohorts'][n]['sha256']
        ind = np.load(f, allow_pickle=False)
        assert np.unique(ind).size == len(ind) == 3 * int(n) and set(ind) <= dev
        by_group, sample_ids = {}, set()
        for i in ind:
            r = rows[i]
            role = r.get('archive_role') or r.get('generator') or 'real'
            assert role in roles and int(r['label']) == int(role != 'real')
            g = by_group.setdefault(r['ancestor_id'], {})
            assert role not in g and r['sample_id'] not in sample_ids
            g[role] = int(i)
            sample_ids.add(r['sample_id'])
        assert len(by_group) == int(n)
        panels[n] = [[g[k] for k in roles] for g in by_group.values()]
        orders[n] = sorted({','.join(g) for g in by_group.values()})
    assert set(map(tuple, panels['989'])) <= set(map(tuple, panels['993']))
    for pos, seed in enumerate([101, 103, 107]):
        for arm in ('i1d1', 'i1d0'):
            t = b / f'{seed}-{arm}'
            run = j['endpoints'][f'{seed}/{arm}']
            e = json.loads((t / 'complete.json').read_text())
            assert digest(t / 'complete.json') == run['receipt_sha256']
            assert digest(t / 'latest.pt') == e['checkpoint_sha256']
            assert digest(t / 'schedule.json') == run['schedule_sha256']
            assert (e['seed'], e['arm'], e['updates'], e['visits']) == (seed, arm, 918, 57840)
            assert e['endpoint_replay_max_abs_delta'] == 0 and run['queue']['exit_code'] == 0
            tim.append(e['gpu_service_wall_seconds'])
            for pool, f in [('399', ov / f'seed{seed}' / arm / 'update918/scores.npz'), ('484', t / 'scores.npz')]:
                assert digest(f) == (e['scores_sha256'] if pool == '484' else run['old_scores_sha256'])
                with np.load(f, allow_pickle=False) as z:
                    ids, scores, cal = z['dev_indices'], z['exact'], z['calibration']
                assert len(cal) == 400 and set(ids) == dev and len(ids) == len(dev) == len(scores)
                assert np.isfinite(scores).all() and np.isfinite(cal).all()
                lut = dict(zip(ids, scores))
                for n, groups in panels.items():
                    m = measured(np.array([[lut[i] for i in triple] for triple in groups]), cal)
                    for a, val in m.items():
                        err.append(abs(val - j['metrics'][n][arm][pool][a]['per_seed'][pos]))
                    out.setdefault(f'{n}/{arm}/{pool}', []).append(m)
    assert max(err) < 1e-10, max(err)
    means = {k: {a: float(np.mean([t[a] for t in table])) for a in table[0]} for k, table in out.items()}
    return dict(b_commit='367e00d3504d85c9ae8a1525589048598537dc68', receipt_sha256=digest(receipt),
                checked_points=len(err), max_abs_difference=max(err), role_order_in_cache=orders,
                gpu_service_seconds=tim, means=means,
                snn_recall_delta_pp=[100 * (v['0.05:fixed:macro'] - u['0.05:fixed:macro'])
                                     for u, v in zip(out['989/i1d1/399'], out['989/i1d1/484'])])


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, allow_nan=False))
