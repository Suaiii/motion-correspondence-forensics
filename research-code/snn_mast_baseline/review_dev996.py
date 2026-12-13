"""CPU-only, paired, post-hoc dev996 review. Run from the cloud project root."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

AB = Path('runs/snn_ab_20261213_v1')
A = AB / 'mech_a/ma_20261213_v1'
B = AB / 'opt_b/b1_20261213_v1'
OLD = Path('runs/r016_overnight_assay_20261213_v1')
CACHE = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
DEV = 'development_test'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def verified(p, digest):
    check(sha(p) == digest, str(p))
    return p


def load(p, digest):
    return json.loads(verified(p, digest).read_text())


def tensor_file(p, digest):
    return torch.load(verified(p, digest), map_location='cpu', mmap=True, weights_only=True)


def duplicates(keys):
    buckets = defaultdict(list)
    for i, key in enumerate(keys):
        buckets[key].append(i)
    return {tuple(v) for v in buckets.values() if len(v) > 1}


def layout(rows, ids):
    ancestors = sorted({rows[i]['ancestor_id'] for i in ids})
    pairs = {(rows[i]['ancestor_id'], rows[i]['archive_role']): j for j, i in enumerate(ids)}
    check(len(pairs) == len(ids) == 3 * len(ancestors), 'triplets')
    return np.array([[pairs[k, r] for k in ancestors] for r in ROLES])


def cohort(c, dest):
    t = tensor_file(CACHE / 'dense.pt', c['cache_sha256'])
    rows = t['rows']
    lines = verified(CACHE / 'qualification.jsonl', c['qualification']).read_text().splitlines()
    eligible = [r for r in map(json.loads, lines) if r['eligible']]
    q = {r['sample_id']: r for r in eligible}
    check(len(q) == len(eligible) == len(rows) == len({r['sample_id'] for r in rows}) == 4597, 'ID')
    by_ancestor = defaultdict(set)
    splits = defaultdict(list)
    for i, r in enumerate(rows):
        check(all(q[r['sample_id']][k] == v for k, v in r.items()), 'manifest to cache join')
        check(r['label'] == int(r['archive_role'] != 'real'), 'label')
        by_ancestor[r['ancestor_id']].add(r['split'])
        splits[r['split']].append(i)
    check(all(len(s) == 1 for s in by_ancestor.values()), 'ancestor overlap')
    check(layout(rows, splits['train']).shape == (3, 399), 'train')
    cal = splits['calibration']
    check(len(cal) == len({rows[i]['ancestor_id'] for i in cal}) == 400 and
          all(rows[i]['archive_role'] == 'real' for i in cal), 'calibration')
    ids = np.array(splits[DEV], dtype='<i8')
    full = layout(rows, ids)
    check(full.shape == (3, 1000), 'development')
    clusters = duplicates(r['expected_sha256'] for r in rows)
    check(clusters == duplicates(tuple(r['dense_decoded_sha256']) for r in rows) ==
          duplicates(hashlib.sha256(x.numpy().tobytes()).digest() for x in t['residual']), 'duplicate levels')
    b = load(B / 'cache-duplicate-check.json', c['b_evidence'])
    check({r['media_sha256'] for r in b['matches']} == {rows[g[0]]['expected_sha256'] for g in clusters}, 'B collisions')
    blocked, train, collision_roles = set(), set(), Counter()
    pairs = files = 0
    for group in clusters:
        check({rows[i]['split'] for i in group} == {'train', DEV}, 'unexpected collision')
        check(len({rows[i]['archive_role'] for i in group}) == 1, 'cross-role')
        for i in group:
            r = rows[i]
            verified(Path(r['path']), r['expected_sha256'])
            files += 1
            if r['split'] == DEV:
                blocked.add(r['ancestor_id'])
                collision_roles[r['archive_role']] += 1
                for j in group:
                    if rows[j]['split'] == 'train':
                        check(torch.equal(t['residual'][i], t['residual'][j]), 'residual')
                        pairs += 1
            else:
                train.add(r['ancestor_id'])
    check((len(clusters), len(train), len(blocked), files, pairs) == (4, 3, 4, 12, 9), 'collision counts')
    keep = np.array([rows[i]['ancestor_id'] not in blocked for i in ids])
    selected = ids[keep]
    check(ids[~keep].tolist() == c['exclude_cache_rows'] and
          hashlib.sha256(selected.tobytes()).hexdigest() == c['dev_indices_le_i64'], 'index freeze')
    clean = np.flatnonzero(keep)[layout(rows, selected)]
    check(clean.shape == (3, c['keep_groups']), 'retained development')
    remaining = [i for i in range(len(rows)) if rows[i]['ancestor_id'] not in blocked]
    dup = duplicates(rows[i]['expected_sha256'] for i in remaining)
    check(len(dup) == 2 and all(rows[remaining[j]]['split'] == 'train' for g in dup for j in g), 'post-filter overlap')
    exposed = {}
    for name, sig in c['exposed'].items():
        ix = tensor_file(OLD / name / 'features.pt', sig)['indices']
        check(set(ix) <= set(ids.tolist()), name)
        n = layout(rows, ix).shape[1]
        exposed[name] = dict(groups=n, excluded_groups=len(blocked & {rows[i]['ancestor_id'] for i in ix}))
    with (dest / 'dev_indices.npy').open('xb') as fp:
        np.save(fp, selected, allow_pickle=False)
    report = dict(rows=len(rows), groups=[399, 400, clean.shape[1]], matched_files=files,
                  train_ancestors=len(train), dev_ancestors=len(blocked), collision_dev_rows=collision_roles,
                  cross_residual_pairs=pairs, train_internal_clusters=len(dup), retained_cross_clusters=0,
                  retained_dev_internal_clusters=0, dev_indices_le_i64=c['dev_indices_le_i64'],
                  index_file_sha256=sha(dest / 'dev_indices.npy'), exposed=exposed)
    return ids, full, clean, report


def auc(scores, w):
    # Ties get half credit. Rows are already in the same ancestor order in all roles.
    order = np.argsort(scores[0]); neg = scores[0, order]
    lo = np.searchsorted(neg, scores[1:], 'left')
    hi = np.searchsorted(neg, scores[1:], 'right')
    out = []
    for start in range(0, len(w), 128):
        b = w[start:start + 128]
        cum = np.pad(b[:, order].cumsum(1, dtype=np.int32), ((0, 0), (1, 0)))
        sums = sum((cum[:, l] + cum[:, h]) for l, h in zip(lo, hi))
        out.append((b * sums).sum(1) / (4. * w.shape[1] ** 2))
    return np.concatenate(out)


def cutoff(x, w, fraction):
    order = np.argsort(-x); values, start = np.unique(-x[order], return_index=True)
    cumulative = w[:, order].cumsum(1, dtype=np.int32)[:, np.r_[start[1:]-1, len(order)-1]]
    mass = fraction * len(order)
    idx = (cumulative > mass).argmax(1); row = np.arange(len(w))
    before = np.where(idx == 0, 0, cumulative[row, idx - 1])
    return -values[idx], (mass - before) / (cumulative[row, idx] - before)


def rates(scores, w, cut, part=0.):
    if np.ndim(cut) == 0:
        return (scores > cut).astype(np.float64) @ w.T / w.shape[1]
    return np.array([(((s > cut[:, None]) * w).sum(1) + part * ((s == cut[:, None]) * w).sum(1))
                     for s in scores]) / w.shape[1]


def measure(seed, arm, c, a, old, ids, full, clean, w, wc):
    base = Path(old['run']) / 'curves' / f'seed{seed}' / arm
    scores = {}
    for step in ('918', '3060'):
        record = old['matrix'][str(seed)][arm]['checkpoints'][step]
        path = verified(base / f'update{step}/scores.npz', record['scores_sha256'])
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['dev_indices'], ids), 'score order')
            scores[step] = z['exact']
            check(np.isfinite(scores[step]).all(), 'nonfinite')
            if step == '918':
                cal, cuts = z['calibration'], record['thresholds']
                check(a['files'][str(seed)]['arms'][arm]['checkpoint_sha256'] == record['checkpoint_sha256'], 'weights')
    folder = A / f'seed{seed}'; rec = a['files'][str(seed)]
    ready = load(folder / 'ready.json', rec['ready_sha256'])
    check(ready['scores_sha256'] == rec['scores_sha256'] and ready['seed'] == seed, 'replay receipt')
    with np.load(verified(folder / 'scores.npz', rec['scores_sha256']), allow_pickle=False) as z:
        x = z[arm]
        check(np.array_equal(z['indices'], ids) and x.shape == (4, 4, 3000) and np.isfinite(x).all(), 'replay')
        check((x[:, 0] == scores['918']).all(), 'original')
    old_w = np.ones((1, full.shape[1]), dtype=np.int16)
    old_drop = auc(x[0, 0][full], old_w) - np.mean([auc(v[full], old_w) for v in x[:, 2]])
    ref = a['metrics']['auc/macro'][arm]['O_minus_H']['by_seed'][c['seeds'].index(seed)]
    check(abs(old_drop.item() - ref) < 1e-12, 'original A1 estimate')
    orig = scores['918'][clean]; histories = [v[clean] for v in x[:, 2]]
    m = {'auc_O': auc(orig, w), 'auc_H': np.mean([auc(s, w) for s in histories], axis=0)}
    m['auc_O-H'] = m['auc_O'] - m['auc_H']
    for k, name in [(1, 'R'), (3, 'J')]:
        m['auc_' + name] = np.mean([auc(v[clean], w[:1]) for v in x[:, k]], axis=0)
    m['auc_3060'] = auc(scores['3060'][clean], w[:1])
    m['auc_3060-918'] = m['auc_3060'] - m['auc_O'][:1]
    for f in ('0.05', '0.01'):
        cut = cuts[f]['threshold']; new, _ = cutoff(cal, wc, float(f))
        check(new[0] == cut and (cal > cut).mean() == float(f), 'threshold')
        fixed = rates(orig, w, cut)
        pert = np.mean([rates(s, w, cut) for s in histories], axis=0)
        for key, v in [('O', fixed), ('H', pert), ('O-H', fixed - pert)]:
            m[f + '_fpr_' + key] = v[0]
            m[f + '_macro_' + key] = v[1:].mean(0)
            for role, rate in zip(ROLES[1:], v[1:]):
                m[f + '_' + role + '_' + key] = rate[:1]
        if f == '0.05':
            eq = rates(orig, w, *cutoff(orig[0], w, .05))
            check(np.allclose(eq[0], .05), 'matched FPR')
            m['matched5_macro_O'] = eq[1:].mean(0)
            boot = rates(orig, w, new)
            m['recal5_macro_O'] = boot[1:].mean(0)
            m['recal5_fpr_O'] = boot[0]
            m['recal5_macro_O-H'] = m['recal5_macro_O'] - np.mean([rates(s, w, new)[1:].mean(0) for s in histories], axis=0)
    return m


def summarize(mat, sw):
    values = mat[:, 0]; n = len(values)
    loo = (values.sum() - values) / (n - 1)
    out = dict(point=float(values.mean()), positive=int((values > 0).sum()), loo=[float(loo.min()), float(loo.max())])
    if mat.shape[1] > 1:
        joint = np.einsum('ij,ji->i', sw, mat[:, 1:]) / n
        out['ci95'] = np.quantile(joint, [.025, .975]).tolist()
    return out


def main(cfg, commit):
    torch.set_num_threads(1)
    c = json.loads(cfg.read_text()); dest = Path(c['run'])
    check(cfg.resolve().parent == dest.resolve(), 'run directory')
    a = load(A / 'stats-final-dd4a459/summary.json', c['a_summary'])
    old = load(OLD / 'clean-summary.json', c['summary_sha256'])
    check(a['seeds'] == old['paired_seeds'] == c['seeds'] and old['code_commit'] == c['frozen_commit'] and
          old['cache_sha256'] == c['cache_sha256'], 'matrix')
    ids, full, clean, audit = cohort(c, dest)
    rng = np.random.default_rng(c['bootstrap_seed'])
    def weights(n):
        return rng.multinomial(n, np.full(n, 1/n), c['bootstrap_draws']).astype(np.int16)
    def include_point(n):
        return np.vstack((np.ones(n, dtype=np.int16), weights(n)))
    w = include_point(clean.shape[1]); wc = include_point(400); sw = weights(len(c['seeds']))
    pairs = []
    for seed in c['seeds']:
        pairs.append([measure(seed, arm, c, a, old, ids, full, clean, w, wc) for arm in c['arms']])
        print('verified', seed, flush=True)
    metrics = {}
    for key in pairs[0][0]:
        left, right = [np.array([pair[i][key] for pair in pairs]) for i in (0, 1)]
        metrics[key] = {k: summarize(x, sw) for k, x in zip(['snn', 'continuous', 'delta'], [left, right, left-right])}
    passed = all(metrics['auc_O-H'][k]['ci95'][0] > 0 and metrics['auc_O-H'][k]['loo'][0] > 0 for k in ('snn', 'delta'))
    out = dict(run=c['run'], commit=commit, config_sha256=sha(cfg), script_sha256=sha(Path(__file__)),
               seeds=c['seeds'], draws=c['bootstrap_draws'], audit=audit, metrics=metrics, integration_design=passed,
               primary_by_seed=[[float(x['auc_O-H'][0]) for x in pair] for pair in pairs])
    with (dest / 'result.json').open('x') as f:
        f.write(json.dumps(out, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
