"""Read-only controller review. Run on the archive host, CPU only; stdout is aggregate JSON."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/root/autodl-tmp/cvpr27')
RUN = ROOT / 'runs/snn_ab_20261213_v1'
A = RUN / 'mech_a/ar6_state_v1/ba110a59c777e023e2394aa3d7ffff40310341b4'
B = RUN / 'opt_b/b10_tail_audit_v1/9d537b98559616666db8100d993fd2fe0bcf1d15'
D = RUN / 'opt_b/b4_cross_render_v1'
OLD = RUN / 'opt_b/b9_tail_v2'
REF = A / 'code/research/records/2026-12-04-snn-propagation/joint-ab'
SEEDS, SOURCES, ARMS = (101, 103, 107), ('H', 'W'), ('i1d1', 'i1d0')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
METHODS = ('T0', 'T2', 'T1', 'T1_restore', 'T1_head', 'T3', 'aligned', 'sham')
CHOICES = ('D', 'random', 'hard')
CELLS = list(product(SEEDS, SOURCES, ARMS))


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Bad seal {path}')
    return path


def load(path, expected=None):
    if expected:
        verify(path, expected)
    return json.loads(path.read_text())


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cohort(shared, receipt):
    views = load(D / 'views.json', receipt['inputs']['inputs']['views_sha256'])['rows']
    rows = {r['row']: r for r in views}
    assert len(rows) == len(views) == 4576
    train, cal, dev = parts = [np.array(sorted(i for i, r in rows.items() if r['split'] == s))
                              for s in ('train', 'calibration', 'development_test')]
    assert [len(x) for x in parts] == [1197, 400, 2979]
    for k in ('ancestor_id', 'sample_id', 'media_sha256', 'original_rgb_sha256'):
        groups = [{rows[i][k] for i in p} for p in parts]
        assert len(set.union(*groups)) == sum(map(len, groups))
    assert all(r['label'] == int(r['role'] != 'real') for r in views)
    assert all(rows[i]['role'] == 'real' for i in cal)

    def layout(ids, n):
        lookup = {(rows[i]['ancestor_id'], rows[i]['role']): i for i in ids}
        order = sorted({a for a, _ in lookup})
        assert len(order) == n and len(lookup) == len(ids) == 3*n
        return np.array([[lookup[a, r] for a in order] for r in ROLES])

    panels = {}
    for n in (989, 993):
        item = shared['source_index'][str(n)]
        ids = np.load(verify(ROOT / shared['panel_path'] / item['file'], item['sha256']))
        panels[n] = layout(ids, n)
    assert set(panels[989].flat) < set(panels[993].flat) == set(dev)
    return layout(train, 399), cal, dev, panels


def readout(state):
    """Collapse the entire O head (EMA included) to 8 x 3 coefficients + offset."""
    w = {k: v.double().numpy() for k, v in state.items()
         if k.startswith(('auxiliary_head', 'anomaly_', 'gate_projection'))}
    a, g = np.split(w['auxiliary_head.weight'][0], 2)
    mix = np.exp(w['anomaly_weights'])
    ema = np.tril(.5 ** (1 + np.subtract.outer(np.arange(8), np.arange(8))))
    wa = np.outer(a @ w['anomaly_projection.weight'] @ ema, mix/mix.sum())
    wg = (g @ w['gate_projection.weight']).reshape(8, 3)
    bias = (w['auxiliary_head.bias'][0] + a @ w['anomaly_projection.bias']
            + g @ w['gate_projection.bias'])
    return wa, wg, bias


def replay(cell, original, rec, ref, rows, zero, primary):
    tag = '-'.join(map(str, cell))
    folder = A / 'models' / tag
    meta = load(folder / 'complete.json', rec['models'][tag]['seal'])
    assert meta['tag'] == tag and meta['commit'] == A.name and meta['unchanged']
    assert meta['checkpoint_sha256'] == ref['checkpoint_sha256']
    assert tuple(meta['conditions']) == METHODS and meta['clips'] == len(rows)
    pieces, stats, indices = [], [], []
    steps = [meta['steps'].index(k) for k in ('head_mean', 'head_max', 'head_sd')]
    for item in meta['files']:
        with np.load(verify(folder / item['name'], item['sha256'])) as z:
            indices.append(z['rows'])
            pieces.append(z['logits'])
            stats.append(z['step'][:, :, steps, :].transpose(0, 1, 3, 2))
    assert np.array_equal(np.concatenate(indices), rows)
    logits, gate = np.concatenate(pieces).astype(float), np.concatenate(stats).astype(float)
    assert logits.shape == (len(rows), 8) and np.isfinite(logits).all()
    assert np.array_equal(logits[:, 0], original)
    assert (logits[zero, 6:] == logits[zero, :1]).all()
    assert np.array_equal(gate[:, 4], gate[:, 0][:, [0, 3, 6, 2, 5, 1, 7, 4]])
    state = torch.load(D / 'models' / (tag+'-D') / 'latest.pt',
                       mmap=True, weights_only=True, map_location='cpu')['model']
    wa, wg, bias = readout(state)
    err = np.abs((gate*(wa+wg)).sum((2, 3)) + bias - logits).max()
    assert err < 1e-5, (tag, err)
    return logits.T, len(pieces), err, gate[primary], wa, wg


def archives():
    a = load(A/'export/receipt.json', 'd1cf122b3647a2a502a72defe6fbf195eb495d149f20982adeb2bf77364cebf1')
    b = load(B/'export/B10_RECEIPT.json', 'd145df05c60696ee20b258bb381194167cd9be44fd297dadf0a8ca76611474a9')
    assert load(A/'exit.json')['exit_code'] == load(B/'exit.json')['exit_code'] == 0
    assert a['manifest']['release'] == b['release'] == '916fd3791df84fb1eb3bc66b6c392f1ad0b9bfe7'
    assert a['manifest']['commit'] == A.name and b['commit'] == B.name
    for section in ('inputs', 'cross', 'frozen', 'layers'):
        for name, obj in a[section]['exports'].items():
            verify(A/'export'/(name+'.csv'), obj['sha256'])
    for name, seal in b['export_sha256'].items():
        verify(B/'export'/name, seal)
    shared = load(REF/'ROUND_TRANSFER_20261215.json',
                  '74d18a156f5e6caa85e9dc4b0280a06169aab73a775c69c6d0b959524a8e98b1')['read_only']
    refs = load(REF/'ar5-b9/B4_D_REFERENCE.json', b['inputs']['b4_reference'])['endpoints']
    old = load(OLD/'receipt.json', '82258c558ee2cdc81e7aa86a00e60d7e1ee770018af5b013259039e0bad0f458')
    train, cal, dev, panels = cohort(shared, a)
    rows = np.r_[cal, dev]
    with np.load(verify(RUN/'mech_a/ar5_transport_v2/evaluation/fields.npz',
                        a['inputs']['fields']['evaluation']['field_sha256'])) as z:
        assert np.array_equal(rows, z['rows'])
        moved = (z['aligned'] != np.arange(196)).sum((1, 2))
    idx = np.full(rows.max()+1, -1, int)
    idx[rows] = np.arange(len(rows))
    maps = {n: idx[ids] for n, ids in panels.items()}
    output = dict(chunks=0, head_abs_error=0, t0_max_error=0, models=0,
                  moved_cells=moved[maps[989]].sum(1).tolist(),
                  zero_motion=(moved[maps[989]] == 0).sum(1).tolist())
    counts, scores, heads = {}, {}, {}
    for cell in CELLS:
        tag = '-'.join(map(str, cell))
        ref = refs[tag+'-D']
        for m in CHOICES:
            name = tag+'-'+m
            folder = (D if m == 'D' else OLD)/'models'/name
            meta = load(folder/'complete.json', ref['receipt_sha256'] if m == 'D' else None)
            assert meta['steps'] == 612 and meta['visits'] == 38560
            assert meta['order'] == ref['order'] and meta['lr'] == ref['lr']
            if m == 'D':
                assert meta['scores_sha256'] == ref['scores_sha256']
                assert meta['checkpoint_sha256'] == ref['checkpoint_sha256']
            else:
                assert meta == old['models'][name] and meta['initial'] == ref['initial_sha256']
                assert meta['baseline_checkpoint'] == ref['checkpoint_sha256'] and meta['weight'] == .25
                sel = load(folder/'selection.json', meta['selection_sha256'])
                assert set(map(int, sel)) <= set(train[0])
                x = np.array([sel.get(str(i), 0) for i in train[0]])
                assert x.sum() == 1224 and min(x) >= 0
                counts[name] = x
            verify(folder/'latest.pt', meta['checkpoint_sha256'])
            with np.load(verify(folder/'scores.npz', meta['scores_sha256'])) as z:
                assert np.array_equal(z['cal_indices'], cal) and np.array_equal(z['dev_indices'], dev)
                y = np.r_[z['calibration'], z['original']].astype(float)
                assert y.shape == rows.shape and np.isfinite(y).all()
                scores[cell, m] = y
        data, chunks, err, g, wa, wg = replay(cell, scores[cell, 'D'], a, ref, rows,
                                              moved == 0, maps[989])
        output['chunks'] += chunks
        output['models'] += 1
        output['head_abs_error'] = max(err, output['head_abs_error'])
        heads[cell] = (g, wa, wg)
        scores.update({(cell, m): y for m, y in zip(METHODS, data, strict=True)})
    return output, scores, maps, counts, heads


def operating(y, anchor, ids, src):
    real, seen, held = y[ids[[0, 1, 2] if src == 'H' else [0, 2, 1]]]
    data = np.array([real, seen, held])
    n = len(real)
    tr, fixed, decisions = {}, {}, {}
    for level, rank in (('0.05', 21), ('0.01', 5)):
        cut = np.partition(anchor[:400], -rank)[-rank]
        tr[level] = cut
        decisions[level] = data > cut
        for key, x in zip(('fpr', 'seen', 'held'), decisions[level]):
            fixed[level+'|fixed|'+key] = x.mean()
    # Independent empirical ROC: credit the fractional observation at each tied score.
    ordered = np.sort(real)
    for role, fake in [('seen', seen), ('held', held)]:
        lt = np.searchsorted(ordered, fake)
        le = np.searchsorted(ordered, fake, side='right')
        fixed['auroc|'+role] = (lt + le).mean()/(2*n)
        fixed['equal5|'+role] = np.clip((.05*n - (n-le))/np.maximum(le-lt, 1), 0, 1)[le>lt].sum()/n
        fixed['equal5|'+role] += ((le == lt) & (n-le < .05*n)).mean()
    return tr, fixed, decisions


def point_audit(scores, maps, counts):
    error, verified = 0., 0
    records, decisions, modes = {}, {}, {}
    for line, methods, path in [('a', METHODS, A/'export/frozen_endpoints.csv'),
                                ('b', CHOICES, B/'export/B10_ENDPOINTS.csv')]:
        data = table(path)
        assert len(data) == 2*len(CELLS)*len(methods)
        for row in data:
            cell = (int(row['seed']), row['source'], row['arm'])
            n, m = int(row['panel']), row['method']
            y = scores[cell, m]
            anchor = scores[cell, 'D'] if line == 'a' else y
            cuts, fixed, dec = operating(y, anchor, maps[n], cell[1])
            assert (n, cell, m) not in records
            records[n, cell, m] = fixed
            decisions[n, cell, m] = dec
            for label, cut in zip(('cut5', 'cut1') if line == 'a' else
                                  ('threshold_rank21', 'threshold_rank5'), cuts.values()):
                assert float(row[label]) == cut
            for key, v in fixed.items():
                field = key if line == 'a' else key.replace('|', ':').replace('equal5', 'matched5')
                error = max(error, abs(float(row[field])-v))
                verified += 1
    assert error <= 1e-12
    for row in table(B/'export/B10_SELECTION.csv'):
        x = counts[row['endpoint']]
        assert int(row['unique']) == (x>0).sum() and x.max() == int(row['max_selected'])
        assert abs(float(row['top10_fraction']) - np.sort(x)[-10:].sum()/1224) < 1e-12
        assert abs(float(row['hhi']) - np.sum((x/1224)**2)) < 1e-12
    for row in table(B/'export/B10_MODES.csv'):
        n, src, arm = int(row['panel']), row['source'], row['arm']
        alpha, role, unit = row['target'], row['role'], row['unit']
        i = ('real', 'seen', 'held').index(role)
        codes = np.array([sum(bit * decisions[n, (s, src, arm), m][alpha][i]
                              for bit, m in zip((4, 2, 1), CHOICES)) for s in SEEDS])
        flags = codes[:,:,None] == np.arange(8)
        if unit == 'events':
            tally = flags.sum((0, 1))
            if n == 989 and alpha == '0.05' and arm == ARMS[0]:
                modes[src+'-'+role] = tally.tolist()
        elif unit == 'any_seed':
            tally = flags.any(0).sum(0)
        else:
            tally = flags[SEEDS.index(int(unit))].sum(0)
        assert all(int(row[f'bits_{j:03b}']) == x for j, x in enumerate(tally))
    for row in table(A/'export/frozen_exchanges.csv'):
        if row['tier'] != 'all':
            continue
        key = int(row['panel']), (int(row['seed']), row['source'], row['arm'])
        i = ('fpr', 'seen', 'held').index(row['role'])
        x, y = [decisions[*key, m][row['alpha']][i] for m in row['contrast'].split('-')]
        assert (x & ~y).sum() == int(row['gain']) and (y & ~x).sum() == int(row['loss'])
    return dict(point_checks=verified, max_point_error=error, b_modes_D_random_hard=modes), records


def resampled(real, fake, anchor, w, cw):
    """Use weighted empirical CDFs for fixed, recalibrated and matched held recall."""
    n = len(real)
    def cdf(x, mass):
        order = np.argsort(x)
        cumulative = np.zeros((len(mass), len(x)+1), dtype=np.int16)
        np.cumsum(mass[:, order], axis=1, out=cumulative[:, 1:])
        return x[order], cumulative

    r, cr = cdf(real, w)
    f, cf = cdf(fake, w)
    c, cc = cdf(anchor, cw)
    j = np.arange(len(w))
    # First ascending index above the remaining negative mass.
    cut = r[(cr[:, 1:] <= .95*n).sum(1)]
    lo, hi = np.searchsorted(r, cut), np.searchsorted(r, cut, 'right')
    fraction = (cr[j, hi] - .95*n) / (cr[j, hi] - cr[j, lo])
    lower = cf[j, np.searchsorted(f, cut)]
    upper = cf[j, np.searchsorted(f, cut, 'right')]
    matched = (n - upper + fraction*(upper-lower))/n
    ccut = c[(cc[:, 1:] <= 379).sum(1)]
    return {'equal5|held': matched,
            '0.05|fixed|held': 1-cf[:, np.searchsorted(f, c[-21], 'right')]/n,
            '0.05|fixed|fpr': 1-cr[:, np.searchsorted(r, c[-21], 'right')]/n,
            '0.05|recalibrated|held': 1-cf[j, np.searchsorted(f, ccut, 'right')]/n}


def paired(scores, maps):
    rng = np.random.default_rng(5107103)
    def mass(k):
        x = rng.multinomial(k, np.full(k, 1/k), size=4000)
        return np.vstack([np.ones(k, dtype=np.int16), x.astype(np.int16)])
    checked, error = 0, 0.
    for n, ids in maps.items():
        w, cw, sw = mass(n), mass(400), mass(3)
        draws = {}
        for cell, m in product(CELLS, METHODS+CHOICES[1:]):
            y = scores[cell, m]
            anchor = scores[cell, 'D'] if m in METHODS else y
            test = ids[2 if cell[1] == 'H' else 1]
            draws[cell, m] = resampled(y[ids[0]], y[test], anchor[:400], w, cw)
            draws[cell, 'D'] = draws[cell, 'T0']
        for path in (A/'export/frozen_contrasts.csv', B/'export/B10_PAIRED.csv'):
            for row in table(path):
                metric = row['metric'].replace(':', '|').replace('matched5', 'equal5')
                if int(row['panel']) != n or metric not in draws[CELLS[0], 'T0']:
                    continue
                p, q = row['contrast'].split('-')
                def delta(s, arm):
                    sources = SOURCES if row['source'] == 'macro' else [row['source']]
                    return np.mean([draws[(s, src, arm), p][metric] - draws[(s, src, arm), q][metric]
                                    for src in sources], axis=0)
                arm = row['arm']
                raw = np.stack([delta(s, arm) if arm in ARMS else delta(s, ARMS[0])-delta(s, ARMS[1])
                                for s in SEEDS], 1)
                per_seed = raw[0]
                dist = (raw*sw).mean(1)
                actual = np.r_[dist[0], np.percentile(dist[1:], [2.5, 97.5]),
                               per_seed, (per_seed.sum()-per_seed)/2]
                target = np.array(list(row.values())[5:14], float)
                error = max(error, abs(target-actual).max())
                checked += 1
    assert checked == 720 and error <= 1e-12, (checked, error)
    return dict(paired_rows=checked, max_paired_error=error)


def tail_average(real, fake):
    """Mean held recall over empirical 1%-5% FPR, linear within ties; descriptive only."""
    ordered = np.sort(real)
    n = len(real)
    start = 1 - np.searchsorted(ordered, fake, side='right')/n
    end = 1 - np.searchsorted(ordered, fake)/n
    def area(t):
        rise = np.clip(t-start, 0, end-start)
        return np.maximum(t-end, 0) + .5*rise**2/np.where(end == start, 1, end-start)
    return (area(.05)-area(.01)).mean()/.04


def diagnostic(scores, maps, counts, heads, records):
    # Post hoc sensitivity checks; neither changes the frozen thresholds in records.
    reset, tail, readout_parts, gate_variation = {}, {}, {}, {}
    for cell in CELLS:
        seed, src, arm = cell
        tag = '-'.join(map(str, cell))
        order = [0, 2 if src == 'H' else 1]
        ids = maps[989][order]
        old, new = scores[cell, 'T0'], scores[cell, 'T2']
        cut = np.sort(new[:400])[-21]
        reset[tag] = dict(threshold_change=cut-np.sort(old[:400])[-21],
                          real_hits=int((new[ids[0]] > cut).sum()),
                          held_hits=int((new[ids[1]] > cut).sum()),
                          real_sd=[x[ids[0]].std() for x in (old, new)],
                          held_mean_minus_real=[x[ids[1]].mean()-x[ids[0]].mean() for x in (old, new)])
        tail[tag] = {m: tail_average(*scores[cell, m][ids]) for m in CHOICES}
        g, wa, wg = heads[cell]
        # Spatial gate summaries on steps 1..7; variance across clips, not across positions.
        gate_variation[tag] = {}
        for role, index in zip(('real', 'held'), order):
            gate_variation[tag][role] = {}
            for m in ('T0', 'T2'):
                data = g[index, :, METHODS.index(m), 1:]
                mean = data[:, :, 0]
                gate_variation[tag][role][m] = dict(
                    mean=mean.mean(), below_001=(mean < .01).mean(), above_099=(mean > .99).mean(),
                    across_clip_rms_sd=np.sqrt(data.var(axis=0).mean(axis=0)).tolist())
        # Absolute magnitudes can cancel. Report signed class separation contributions instead.
        contrast = g[order[1]].mean(0)-g[0].mean(0)
        readout_parts[tag] = {}
        for m in ('T0', 'T2', 'T1_restore', 'T1_head'):
            d = contrast[METHODS.index(m)]
            expected = scores[cell, m][ids[1]].mean() - scores[cell, m][ids[0]].mean()
            assert abs((d*(wa+wg)).sum() - expected) < 1e-5
            readout_parts[tag][m] = [(d*wa).sum(), (d*wg).sum()]
    summary = {}
    for arm, source in product(ARMS, (*SOURCES, 'macro')):
        use = [c for c in CELLS if c[2] == arm and source in (c[1], 'macro')]
        tags = ['-'.join(map(str, c)) for c in use]
        avg = lambda table, k: np.mean([table[tag][k] for tag in tags])
        rates = {m: {k: np.mean([records[989, c, m][k] for c in use])
                     for k in ('0.05|fixed|fpr', '0.05|fixed|held', '0.05|fixed|seen',
                               'equal5|held', 'auroc|held')}
                 for m in METHODS+CHOICES[1:]}
        selection = {}
        for m in CHOICES[1:]:
            a = np.stack([counts[tag+'-'+m] for tag in tags])
            selection[m] = dict(unique=(a>0).sum(1).mean(),
                                top10=np.sort(a)[:, -10:].sum(1).mean()/1224)
        summary[arm+'-'+source] = dict(
            levels=rates, real_recut=avg(reset, 'real_hits')/989,
            held_recut=avg(reset, 'held_hits')/989,
            average_recall_fpr01_to_05={m: avg(tail, m) for m in CHOICES}, selection=selection)
    return dict(primary_summary=summary, posthoc_T2_own_calibration=reset,
                posthoc_held_minus_real_logit_EMA_and_direct=readout_parts,
                posthoc_gate_steps_1_to_7=gate_variation,
                posthoc_average_recall_fpr01_to_05=tail)


if __name__ == '__main__':
    torch.set_num_threads(1)
    audit, scores, maps, counts, heads = archives()
    checked, records = point_audit(scores, maps, counts)
    result = dict(release='916fd3791df84fb1eb3bc66b6c392f1ad0b9bfe7', A=A.name, B=B.name,
                  checks={**audit, **checked, **paired(scores, maps)},
                  **diagnostic(scores, maps, counts, heads, records))
    print(json.dumps(result, indent=2, allow_nan=False))
