"""Post hoc, CPU-only ROC and calibration sensitivity from sealed development scores.

Run from the cloud project root. No checkpoints, new scores or thresholds are written.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path('runs/r016_overnight_assay_20261213_v1')
SUMMARY = '26be2d7c44035962b31fcc7492e901812915dbb3eb64ad586aa25f12c38e76ab'
CACHE = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt')
ROLES = ['real', 'HunyuanVideo', 'Wan2.1']
SEED = 12132026
DRAWS = 4000


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for piece in iter(lambda: f.read(2**20), b''):
            h.update(piece)
        return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def weights(rng, n):
    draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    return np.vstack([np.ones(n), draws]).astype(np.int16)


def quantiles(scores, w, num):
    # Strict > cutoff: threshold is the first excluded real. For a weighted
    # empirical ROC, include only the necessary fraction of a tied block.
    order = np.argsort(-scores)
    values, first = np.unique(-scores[order], return_index=True)
    cumulative = np.cumsum(w[:, order], axis=1, dtype=np.int32)
    if len(first) != len(order):
        cumulative = cumulative[:, np.r_[first[1:] - 1, len(order) - 1]]
    ix = np.argmax(cumulative > num, axis=1)
    row = np.arange(len(w))
    before = np.where(ix > 0, cumulative[row, ix - 1], 0)
    return -values[ix], (num - before) / (cumulative[row, ix] - before)


def rates(logits, w, cut, frac):
    result = []
    for v in logits:
        above = ((v > cut[:, None]) * w).sum(1)
        same = ((v == cut[:, None]) * w).sum(1)
        result.append((above + frac * same) / w.shape[1])
    return np.stack(result)


def report(data, sw):
    out = {}
    for name, a in zip(['fpr', 'hunyuan', 'wan', 'macro_recall'],
                       [*data.transpose(1, 0, 2), data[:, 1:].mean(1)]):
        agg = (a * sw.T).sum(0) / sw.shape[1]
        out[name] = dict(mean=float(agg[0]), ci95=np.quantile(agg[1:], [.025, .975]).tolist(),
                         positive_pairs=int((a[:, 0] > 0).sum()))
    return out


def main():
    torch.set_num_threads(2)
    src = ROOT / 'clean-summary.json'
    require(digest(src) == SUMMARY, 'clean summary identity')
    d = json.loads(src.read_text())
    require(digest(CACHE) == d['cache_sha256'], 'cache identity')
    rows = torch.load(CACHE, mmap=True, weights_only=True, map_location='cpu')['rows']
    ids = np.array([i for i, r in enumerate(rows) if r['split'] == 'development_test'])
    roles = np.array([rows[i].get('archive_role') or rows[i].get('generator') or 'real' for i in ids])
    ancestors, ix = np.unique([rows[i]['ancestor_id'] for i in ids], return_inverse=True)
    ordered = []
    for role in ROLES:
        mask = np.flatnonzero(roles == role)
        ordered.append(mask[np.argsort(ix[mask])])
        require(np.array_equal(ix[ordered[-1]], np.arange(1000)), 'role pairing')
    cal_ids = [r['ancestor_id'] for r in rows if r['split'] == 'calibration']
    require(len(cal_ids) == len(set(cal_ids)) == 400 and not set(cal_ids).intersection(ancestors), 'calibration')
    require(np.array_equal([rows[i]['label'] for i in ids], roles != 'real'), 'label mismatch')
    seeds = d['paired_seeds']
    require(len(set(seeds)) == len(seeds) == 14 and not d['unresolved_pairs'], 'incomplete seeds')
    rng = np.random.default_rng(SEED)
    sw, w, cw = (weights(rng, n) for n in [len(seeds), 1000, 400])
    results = {}
    for step in ['918', '3060']:
        for arm in ['i1d1', 'i1d0']:
            for s in seeds:
                rec = d['matrix'][str(s)][arm]['checkpoints'][step]
                path = Path(d['run']) / 'curves' / f'seed{s}' / arm / f'update{step}' / 'scores.npz'
                require(digest(path) == rec['scores_sha256'], 'changed score file')
                with np.load(path, allow_pickle=False) as f:
                    require(np.array_equal(f['dev_indices'], ids), 'different row order')
                    scores, cal = f['exact'][ordered], f['calibration']
                require(np.isfinite(scores).all() and np.isfinite(cal).all() and len(cal) == 400, 'invalid scores')
                for al in ['0.05', '0.01']:
                    ref = rec['thresholds'][al]
                    cut, _ = quantiles(cal, cw, round(400 * float(al)))
                    require(cut[0] == ref['threshold'], 'different threshold')
                    fixed = (scores > cut[0]).astype(np.int16)
                    r = np.stack([(w * v).sum(1) / 1000 for v in fixed])
                    require(np.array_equal(r[:, 0], [ref['fpr'], *[ref['recall'][g] for g in ROLES[1:]]]), 'rates')
                    boot = rates(scores, w, cut, 0)
                    threshold, share = quantiles(scores[0], w, round(1000 * float(al)))
                    matched = rates(scores, w, threshold, share)
                    require(np.allclose(matched[0], float(al), atol=1e-12, rtol=0), 'ROC alignment')
                    require(np.array_equal(boot[:, 0], r[:, 0]), 'calibration replay')
                    for key, table in [('frozen', r), ('resample_calibration', boot), ('dev_roc_only', matched)]:
                        results.setdefault((step, arm, al, key), []).append(table)
    output = dict(kind='post_hoc_clean_development_only', source_sha256=SUMMARY, seed=SEED, draws=DRAWS,
                  paired_seeds=seeds, n_ancestors=1000, calibration_real=400, verified_score_files=56,
                  unit='fraction', intervals='paired percentile bootstrap', estimates={})
    for al in ['0.05', '0.01']:
        output['estimates'][al] = {}
        for method in ['frozen', 'resample_calibration', 'dev_roc_only']:
            table = {}; gaps = []
            for step in ['918', '3060']:
                a, b = (np.stack(results[step, arm, al, method]) for arm in ['i1d1', 'i1d0'])
                gaps.append(a - b)
                table[step] = dict(i1d1=report(a, sw), i1d0=report(b, sw), gap=report(a - b, sw))
            table['gap_change'] = report(gaps[1] - gaps[0], sw)
            output['estimates'][al][method] = table
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
