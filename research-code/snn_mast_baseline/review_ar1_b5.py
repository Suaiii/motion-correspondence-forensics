"""Read-only independent audit of the archived A-R1 and B5 development predictions.

Run on the project server with python -B, assertions enabled. No training or GPU.
The output is aggregate only. Rates and losses are fractions, not percentages.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch


ROOT = Path('/root/autodl-tmp/cvpr27')
AB = ROOT / 'runs/snn_ab_20261213_v1'
A = AB / 'mech_a/ar1_codec_pair_v4'
B = AB / 'opt_b/b5_transfer_diagnosis_v3'
B4 = AB / 'opt_b/b4_cross_render_v1'
PANELS = AB / 'checks/b_readout_panels_20261213_v1'
SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167]
ARMS = ['i1d1', 'i1d0', 'i0d1', 'i0d0']
ROLES = ['real', 'HunyuanVideo', 'Wan2.1']
A_CONFIG = '8312eaa753948a48c4d7123f6a17794bd9cc396bc502429e546b2c16ec67547f'
HASHES = {
    '989': '6f91311fd097ebd5d4b0567eaa805db52e639dce58ebf3c574a152409bf7cb9d',
    '993': '1db4402cf0aefa187b9ee385727c583b633af7508e633f81ed94b9b849bed298',
}
DRAWS = 4000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, sha=None):
    if sha:
        assert digest(path) == sha, path
    return json.loads(path.read_text())


def panels():
    cache = ROOT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    rows = torch.load(cache, weights_only=True, map_location='cpu', mmap=True)['rows']
    assert len(rows) == len(set(r['sample_id'] for r in rows)) == 4597
    cal = [i for i, r in enumerate(rows) if r['split'] == 'calibration']
    train = [i for i, r in enumerate(rows) if r['split'] == 'train']
    assert len(cal) == len(set(rows[i]['ancestor_id'] for i in cal)) == 400
    assert all(rows[i]['archive_role'] == 'real' for i in cal) and len(train) == 1197
    layouts = {}
    for n, sha in HASHES.items():
        path = PANELS / ('dev' + n + '_indices.npy')
        assert digest(path) == sha
        ids = np.load(path, allow_pickle=False)
        assert len(ids) == 3 * int(n)
        groups = {}
        for idx in ids:
            r = rows[idx]
            assert r['split'] == 'development_test'
            g = groups.setdefault(r['ancestor_id'], {})
            assert r['archive_role'] not in g
            g[r['archive_role']] = int(idx)
        assert len(groups) == int(n)
        layouts[n] = np.array([[groups[key][role] for key in sorted(groups)] for role in ROLES])
    assert set(map(tuple, layouts['989'].T)) < set(map(tuple, layouts['993'].T))
    dev = np.sort(layouts['993'].ravel())
    for i in [*train, *cal, *dev]:
        assert int(rows[i]['archive_role'] != 'real') == rows[i]['label']
    for field in ('expected_sha256', 'ancestor_id'):
        used = set()
        for part in (train, cal, dev):
            keys = {rows[i][field] for i in part}
            assert not keys.intersection(used)
            used.update(keys)
    return dev, cal, layouts


def load_scores(dev, cal):
    aa, bb = {}, {}
    for arm in ARMS:
        seed_scores = []
        for seed in SEEDS:
            file = A / 'score-full' / f'{seed}-{arm}.npz'
            receipt = read(file.with_suffix('.json'))
            assert receipt['artifact_sha256'] == digest(file) and receipt['config_sha256'] == A_CONFIG
            assert receipt['zero_threshold_flips'] and receipt['max_clean_replay'] <= 1e-5
            with np.load(file, allow_pickle=False) as z:
                assert np.array_equal(z['indices'], dev)
                c, v = z['calibration'], z['logits']
            assert v.shape == (len(dev), 3) and c.shape == (400,)
            assert np.isfinite(v).all() and np.isfinite(c).all()
            cut = np.partition(c, -21)[-21]
            assert cut == receipt['thresholds']['0.05']
            seed_scores.append((v, cut))
        aa[arm] = (np.stack([s for s, _ in seed_scores]), np.array([c for _, c in seed_scores]))
    for arm in ARMS[:2]:
        for source in 'HW':
            decisions = []
            for seed in SEEDS:
                name = f'{seed}-{source}-{arm}-D'
                src, dst = [base/'models'/name/'scores.npz' for base in (B4, B)]
                m = read(dst.with_name('complete.json'))
                assert m['scores_sha256'] == digest(dst) and m['frozen_scores_sha256'] == digest(src)
                with np.load(src, allow_pickle=False) as old, np.load(dst, allow_pickle=False) as new:
                    for z in (old, new):
                        assert np.array_equal(z['dev_indices'], dev) and np.array_equal(z['cal_indices'], cal)
                    for key, ref in [('00_dev','original'), ('00_cal','calibration'),
                                     ('11_dev','short320'), ('11_cal','short_calibration')]:
                        assert np.array_equal(new[key], old[ref])
                    cut = np.partition(old['calibration'], -21)[-21]
                    values = np.stack([new[tag+'_dev'] for tag in ('00', '10', '01', '11')])
                    assert np.isfinite(values).all()
                    decisions.append(values > cut)
            bb[arm, source] = np.stack(decisions, axis=1)
    return aa, bb


def readiness(dev):
    """Check that both lines can reuse the same frozen B4 D endpoints."""
    receipt = read(B4/'export-5b63131/evidence/B4_RECEIPT.json',
                   '6ce03ffaae3597427b3e8058f3a0b6880165b8b6e0e85c0db239659348e9a8d5')
    weights = []
    for seed in SEEDS:
        for src in 'HW':
            for arm in ARMS[:2]:
                name = f'{seed}-{src}-{arm}-D'
                info = receipt['models'][name]
                place = B4/'models'/name
                assert digest(place/'complete.json') == info['receipt_sha256']
                assert digest(place/'latest.pt') == info['checkpoint_sha256']
                assert digest(place/'scores.npz') == info['scores_sha256']
                weights.append(info['checkpoint_sha256'])
    files = sorted((A/'features').glob('*.npz'), key=lambda f: int(f.stem))
    assert len(files) == 993
    sha = hashlib.sha256()
    ids = []
    cache = ROOT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    clean = torch.load(cache, weights_only=True, map_location='cpu', mmap=True)['residual']
    for file in files:
        seal = read(file.with_suffix('.json'))
        assert seal['config_sha256'] == A_CONFIG and seal['artifact_sha256'] == digest(file)
        sha.update(seal['artifact_sha256'].encode())
        with np.load(file, allow_pickle=False) as shard:
            rows = shard['indices']
            assert rows.shape == (3,) and np.isin(rows, dev).all()
            view = shard['residual']
            assert view.shape[:2] == (3, 3) and np.isfinite(view).all()
            assert np.array_equal(view[0], clean[rows.tolist()].numpy())
            ids.extend(rows.tolist())
    assert np.array_equal(np.sort(ids), dev)
    assert sha.hexdigest() == '02fe371313faea7e8c35ae02b17b797c129b08bcb730cceb4934590003c7bcd5'
    return dict(shards=len(files), original_equals_dense=True, ordered_features_sha256=sha.hexdigest(),
                weights=len(weights), ordered_weights_sha256=hashlib.sha256(''.join(weights).encode()).hexdigest(),
                weight_order='seed ascending, H then W, i1d1 then i1d0')


def draw(rng, n):
    a, _, s = [rng.multinomial(k, np.full(k, 1/k), size=DRAWS) for k in (n, 400, len(SEEDS))]
    a, s = a.astype(float)/n, s.astype(float)/len(SEEDS)

    def resample(x):
        return ((a @ x.T) * s).sum(1)
    return resample


def quantile(x):
    return np.quantile(x, [.025, .975])


class Check:
    def __init__(self):
        self.count = 0
        self.max_error = 0.

    def __call__(self, x, y):
        assert np.shape(x) == np.shape(y)
        error = float(np.max(np.abs(np.subtract(x, y))))
        assert error < 1e-12, (error, str(x)[:130], str(y)[:130])
        self.count += int(np.size(x))
        self.max_error = max(self.max_error, error)


def audit_a(aa, panel, reference, check):
    n = panel.shape[1]
    boot = draw(np.random.default_rng(742913), n)
    out = {}
    loss = {}
    for arm, (logit, cuts) in aa.items():
        x = logit[:, panel, :]
        events = x > cuts[:, None, None, None]
        entry = {}
        for v, view in enumerate(('original', 'crf23', 'crf32')):
            aucs = []
            for i, role in enumerate(ROLES):
                mask = events[:, i, :, v]
                check(mask.mean(1), reference[f'{view}/0.05/frozen/{role}'][arm]['by_seed'])
                if i:
                    aucs.append([np.searchsorted(np.sort(row[0]), row[i], side=side).mean()/n
                                 for row in x[..., v] for side in ('left', 'right')])
            auc = np.array(aucs).reshape(2, len(SEEDS), 2).mean((0, 2))
            check(auc, reference[view+'/auc/macro'][arm]['by_seed'])
            entry[view] = dict(fpr=events[:, 0, :, v].mean(), recall=events[:, 1:, :, v].mean(),
                               auc=auc.mean())
        for i, role in enumerate(ROLES):
            before, after = [events[:, i, :, v] == bool(i) for v in (0, 2)]
            for key, mask in [('new_error', before & ~after), ('corrected', ~before & after)]:
                check(mask.mean(1), reference[f'crf32/0.05/frozen/{role}/{key}'][arm]['by_seed'])
                entry.setdefault(key, []).append(int(mask.sum()))
        loss[arm] = {'real': events[:, 0, :, 2].astype(float) - events[:, 0, :, 0],
                     'macro': events[:, 1:, :, 0].mean(1) - events[:, 1:, :, 2].mean(1)}
        out[arm] = entry
    for metric in ('real', 'macro'):
        d, c, d0, c0 = (loss[k][metric] for k in ARMS)
        for key, matrix in [('i1d1', d), ('discrete_at_i1', d-c), ('interaction', (d-c)-(d0-c0))]:
            ref = reference[f'crf32/0.05/frozen/{metric}/loss'][key]
            ci = quantile(boot(matrix))
            check(matrix.mean(), ref['point'])
            check(ci, ref['ci95'])
            out.setdefault('loss', {}).setdefault(metric, {})[key] = [matrix.mean(), *ci]
    return out


def audit_b(bb, panel, ref, channel, rng, check):
    boot = draw(rng, panel.shape[1])
    out = {}
    for j, target in enumerate('HW', 1):
        other = 'W' if target == 'H' else 'H'
        entry = {}
        losses, hits = [], []
        for arm in ARMS[:2]:
            seen, held = [bb[arm, k][:, :, panel[j]] for k in (target, other)]
            l, r = seen[0] & ~held[0], ~seen[0] & held[0]
            losses.append(l)
            hits.append(held[0])
            for key, mask in [('first_only', l), ('second_only', r), ('both', seen[0] & held[0]),
                              ('neither', ~seen[0] & ~held[0])]:
                check(mask.mean(1), ref[f'{target}/{arm}/migration/{key}']['per_seed'])
            t00, t10, t01, t11 = seen.astype(float) - held
            check(t00.mean(1), ref[f'{target}/{arm}/migration/net']['per_seed'])
            effects = {'P': (t10-t00+t11-t01)/2, 'X': (t01-t00+t11-t10)/2,
                       'I': t11-t01-t10+t00, 'P_minus_X': t10-t01}
            item = dict(lost=int(l.sum()), recovered=int(r.sum()), seen=seen[0].mean(),
                        held=held[0].mean(), transfer_loss=t00.mean())
            for key, value in effects.items():
                rec = channel[f'{target}/{arm}/fixed/net/{key}']
                ci = quantile(boot(value))
                check(value.mean(1), rec['per_seed'])
                check(ci, rec['ci95'])
                item[key] = [value.mean(), *ci]
            entry[arm] = item
        both = losses[0] & losses[1]
        overlap = both.sum()/losses[0].sum()
        interval = quantile(boot(both)/boot(losses[0]))
        record = ref[f'{target}/loss_overlap/paired/second_given_first']
        check(overlap, record['point'])
        check(interval, record['ci95'])
        entry['joint_loss_count'] = int(both.sum())
        entry['overlap_given_snn_loss'] = [overlap, *interval]
        for key, hit in [('both', hits[0] & hits[1]), ('first_only', hits[0] & ~hits[1]),
                         ('second_only', ~hits[0] & hits[1]), ('neither', ~hits[0] & ~hits[1])]:
            check(hit.mean(), ref[f'{target}/cross_arm/{key}']['point'])
            entry.setdefault('cross_arm_counts', {})[key] = int(hit.sum())
        net = hits[0].astype(float) - hits[1]
        ci = quantile(boot(net))
        check(net.mean(), ref[f'{target}/cross_arm/net']['point'])
        check(ci, ref[f'{target}/cross_arm/net']['ci95'])
        entry['snn_minus_continuous_held'] = [net.mean(), *ci]
        out[target] = entry
    return out


def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    a = read(A/'diagnostic-control/operating-points.json',
             'd353bd7776716dcab755f53725eae61329353674bdef312af620fde01101786a')
    assert a['seeds'] == SEEDS and a['draws'] == DRAWS
    cpu = read(B/'cpu.json', 'ab095bca23aa4fa8e365075cf3b8ddc2cda86c43635daebb833f00a90d8ed4b3')
    paths = read(B/'paths.json', '93eab382211523a3d8e8d3405fb3dc9225e33d63ac40e3b2b4839091fd3360f1')
    inputs = read(B/'inputs.json', '8599bbc81fa850425852be61320525eccf25607047d8873f555ef5b5ba92ef26')
    dev, cal, layouts = panels()
    aa, bb = load_scores(dev, cal)
    receipt = dict(a_run=A.name, b_run=B.name, b_reference=B4.name, seeds=SEEDS, rows=len(dev),
                   roles=ROLES, endpoint_files={'A': 56, 'B5': 56, 'B4': 56}, paired_draws=DRAWS,
                   fixed_threshold='score > 21st largest of 400', units='fractions or integer counts',
                   intervals='[point, lower95, upper95]', panels={})
    receipt['readiness'] = readiness(dev)
    rng = np.random.default_rng(202612145)
    for n, layout in layouts.items():
        # Replay the exact group order for each stream of random weights.
        order = np.array(inputs['layouts'][n])[[inputs['layout_roles'].index(r) for r in ROLES]]
        assert set(map(tuple, order.T)) == set(map(tuple, layout.T))
        act, bct = Check(), Check()
        x = audit_a(aa, np.searchsorted(dev, layout), a['panels'][n], act)
        y = audit_b(bb, np.searchsorted(dev, order), cpu['panels'][n]['D/original/0.05/fixed'],
                    paths['panels'][n]['0.05/fixed'], rng, bct)
        receipt['panels'][n] = dict(A=x, B=y, checks={'A': vars(act), 'B': vars(bct)})
    print(json.dumps(receipt, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
