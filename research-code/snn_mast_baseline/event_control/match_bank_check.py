"""Independent Bank1 CPU check from sealed residuals and frozen readouts.

Torch only deserializes the two input caches. NumPy rebuilds the two shared
joint feature banks, training moments, logits, calibration and source metrics.
"""
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'event_a'))
from common import REPO, ROOT, check, free, pin, read, sha, snapshot

DOC = REPO / 'research/records/2026-12-26-snn-event-match'
OUT = ROOT.parent / 'snn_event_match_20261226_v1/bank1'
PARENT = '8e45297c79f4d511379c99097365a1f58575c14e8ae55b2b83170d397bdab0b2'
REAL = 'kinetics400'
HELD = ('Crafter', 'Gen2', 'HotShot', 'Lavie', 'ModelScope', 'MoonValley',
        'MorphStudio', 'Show_1', 'Sora')
DEV = 'development_test'


def features(data, discrete):
    """Independent float64 implementation; neighbor direction is row then column."""
    x = np.asarray(data, dtype=np.float64)
    check(x.shape[1:] == (8, 7, 14, 14) and np.isfinite(x).all(), 'bad residual')
    # Time-major recurrence with integer events and signed rounding residual.
    a = (x / (1. + x)) * 4.
    e = np.zeros_like(a[:, 0])
    for t in range(8):
        v = a[:, t] + e / 2.
        n = np.clip(np.floor(v + .5) if discrete else v, 0., 4.)
        e = v - n
        a[:, t] = n / 4.
    check(not a[:, 0].any() and not a[:, 1, (4, 6)].any(), 'temporal padding')
    mu = np.mean(a, axis=(3, 4), keepdims=True)
    centered = a - mu
    sd = np.sqrt(np.mean(np.square(centered), axis=(3, 4)))
    parts = [np.concatenate((mu[..., 0, 0], sd), axis=2).reshape(len(x), 112)]
    z = centered[:, 2:]
    for left, right in ((z, z), (z[:, :-1], z[:, 1:]),
                        (z[:, :, :, :-1], z[:, :, :, 1:]), (z[..., :-1], z[..., 1:])):
        count = left.shape[-2] * left.shape[-1]
        raw = np.einsum('btihw,btjhw->btij', left, right) / count
        parts.extend([op(raw, axis=1).reshape(len(x), 49) for op in (np.mean, np.std)])
    return np.concatenate(parts, axis=1)


def load_cache(view, digest):
    path = ROOT / 'data' / (view + '.pt')
    seal = read(path.with_suffix('.ready.json'))
    check(seal['verified'] and sha(path) == digest == seal['sha256'], 'parent byte seal')
    data = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    rows = {r['sample_id']: r for r in data['rows']}
    check(len(rows) == len(data['rows']) == len(data['residual']) == seal['n'] and
          all(r['condition'] == view for r in rows.values()), 'cache identity')
    return rows, data['residual'].numpy()


def populations(clean, other):
    check(len(clean) == len({r['ancestor_id'] for r in clean.values()}) == 23557,
          'one video per ancestor')
    train, cal, dev = [[i for i in clean if clean[i]['split'] == s]
                       for s in ('train', 'calibration', DEV)]
    check((len(train), len(cal), len(dev), len(other)) == (12000, 1000, 10557, 10544) and
          all(clean[i]['label'] == 0 for i in cal) and other.keys() <= set(dev), 'split sizes')
    source = {i:r['generator'] or r['real_source'] for i, r in clean.items()}
    check(all((source[i] != REAL) == clean[i]['label'] for i in clean), 'label')
    check(Counter(source[i] for i in train) == {REAL:6000, 'pika':6000}, 'training labels')
    expected = dict(zip(HELD, (1390, 1343, 700, 700, 700, 619, 700, 668, 56)))
    expected.update({REAL:2000, 'pika':1000, 'WildScrape':681})
    check(Counter(source[i] for i in dev) == expected and
          {source[i] for i in set(dev) - other.keys()} == {'WildScrape'}, 'source support')
    fields = ('label', 'ancestor_id', 'split', 'expected_sha256', 'native_pts', 'generator', 'real_source')
    for i, row in other.items():
        check(all(row[k] == clean[i][k] for k in fields) and
              row['native_pts'] == row['render']['rendered_pts'], 'CRF32 identity')
    edges = np.percentile([clean[i]['mean_motion'] for i in train if source[i] == REAL], range(10,100,10))
    check(abs(edges[0] - .008383216429501772) < 1e-14, 'motion cutoff')
    bins = {i:int(np.sum(edges < clean[i]['mean_motion'])) for i in dev}
    return source, bins, train, cal, dev


def auc(neg, pos):
    s = np.sort(neg)
    lower = np.searchsorted(s, pos, side='left')
    upper = np.searchsorted(s, pos, side='right')
    return float((lower + upper).mean() / (2 * len(s)))


def evaluate(scores, ids, source, bins, cuts, expected):
    z = np.array([scores[i] for i in ids])
    label = np.array([source[i] for i in ids])
    motion = np.array([bins[i] for i in ids])
    is_real = label == REAL
    neg = z[is_real]
    target = len(neg) // 20
    boundary = sorted(neg, reverse=True)[target-1]
    weight = (target - int((neg > boundary).sum())) / int((neg == boundary).sum())
    report = {'source':{}, 'cuts':cuts}
    within = []
    check(set(expected['source']) == set(label), 'missing source')
    for key, reference in expected['source'].items():
        mask = label == key
        values = z[mask]
        hits, hits1 = (int((values > c).sum()) for c in cuts)
        n = len(values)
        item = dict(n=n, hits=hits, hits1=hits1, rate=hits/n, rate1=hits1/n)
        if key != REAL:
            item['auc'] = auc(neg, values)
            item['equal'] = float(((values > boundary).sum() + weight * (values == boundary).sum()) / n)
        if key in HELD:
            within.append(sum(auc(z[is_real & (motion == b)], z[mask & (motion == b)]) *
                              (mask & (motion == b)).sum() for b in np.unique(motion[mask])) / n)
        check(all(abs(reference[k] - v) < 1e-12 for k, v in item.items()), 'source mismatch '+key)
        report['source'][key] = item
    for name, mask in [('low', is_real & (motion == 0)), ('other', is_real & (motion != 0))]:
        n = int(mask.sum())
        fp = int(np.sum(z[mask] > cuts[0]))
        report.update({name+'_n':n, name+'_fp':fp, name:fp/n})
    groups = report['source']
    def avg(field, keys=HELD):
        return sum(groups[k][field] for k in keys) / len(keys)
    report.update(recall=avg('rate'), recall1=avg('rate1'), eq=avg('equal'), auc=avg('auc'),
                  within=float(np.mean(within)), fpr=groups[REAL]['rate'], fpr1=groups[REAL]['rate1'],
                  no_sora=avg('rate', HELD[:-1]), seen=groups['pika']['rate'], mixed=groups['WildScrape']['rate'],
                  worst_recall=min(groups[k]['rate'] for k in HELD))
    for k in report.keys() - {'source'}:
        np.testing.assert_allclose(report[k], expected[k], atol=1e-10, rtol=0, err_msg=k)
    return report


def verify(tag, model, predicted, cache, splits, summary):
    mu, sigma, w = [np.asarray(p, dtype=np.float64) for p in model]
    check(mu.shape == sigma.shape == (504,) and w.shape == (505,) and (sigma >= 1e-6).all(), 'joint readout')
    source, bins, train, cal, dev = splits
    result = {}
    for view, key in [('clean', 'ids'), ('crf32', 'cids')]:
        rows, raw = cache[view]
        keys = predicted[key].tolist()
        index = {i:j for j, i in enumerate(rows)}
        check(len(keys) == len(set(keys)) and set(keys) == index.keys(), 'score ID population')
        # Work in cache order, use explicit ID remapping only for comparison with saved predictions.
        feat = np.vstack([features(raw[j:j+96], tag=='shared_D_joint') for j in range(0,len(raw),96)])
        design = (feat - mu) / sigma
        z = np.sum(design * w[:-1], axis=1) + w[-1]
        archived = dict(zip(keys, predicted[tag+'_'+view], strict=True))
        before = np.array([archived[i] for i in rows])
        delta = float(np.max(np.abs(z - before)))
        check(delta < 1e-8, 'logit mismatch')
        by_id = dict(zip(rows, z))
        if view == 'clean':
            c = sorted((float(by_id[i]) for i in cal), reverse=True)
            cuts = [c[50], c[10]]
            cal_old = sorted((archived[i] for i in cal), reverse=True)
            old = [cal_old[50], cal_old[10]]
            ix = [index[i] for i in train]
            x = feat[ix]
            mu_err = float(np.max(np.abs(x.mean(0) - mu)))
            sd_err = float(np.max(np.abs(np.maximum(x.std(0),1e-6) - sigma)))
            check(max(mu_err,sd_err) < 1e-11, 'training scaler')
            loss_grad = np.exp(-np.logaddexp(0., -z[ix])) - [int(source[i] != REAL) for i in train]
            grad = design[ix].T @ loss_grad / len(ix) + .001*w[:-1]
            residual = float(max(abs(loss_grad.mean()), np.max(np.abs(grad))))
            check(residual < 1e-8, 'logistic gradient')
            result['fit'] = dict(n=len(train), max_gradient=residual, max_mean_error=mu_err,
                                 max_scale_error=sd_err, calibration=len(cal))
        flips = [int(((z > c) != (before > o)).sum()) for c, o in zip(cuts, old)]
        check(not any(flips), 'changed decision')
        panel = dev if view == 'clean' else list(rows)
        q = evaluate(by_id, panel, source, bins, cuts, summary[view])
        result[view] = dict(**q, max_abs=delta, flips=flips, n_scores=len(z), n_dev=len(panel))
        print(tag, view, len(z), delta, flips, q['recall'], q['fpr'], flush=True)
    return result


def main():
    check(os.environ.get('CUDA_VISIBLE_DEVICES','') == '', 'CPU only')
    torch.set_num_threads(1)
    free(OUT, 1 << 20)
    rev = snapshot()
    stamp = OUT / 'receipt.json'
    receipt = read(stamp)
    check(receipt['verified'] and receipt['task'] == read(DOC/'bank.json')['run'] and
          receipt['protocol'] == sha(DOC/'BANK.md') and receipt['settings'] == sha(DOC/'bank.json') and
          receipt['commit'] == '7a41957a7abc9e0a55b2c6d137a99138cc30b0ec', 'bank1 release')
    for key, file in [('model','models.json'), ('scores','scores.npz'), ('summary','summary.json')]:
        check(sha(OUT/file) == receipt[key], 'upstream '+key)
    parent = ROOT / 'control/full/receipt.json'
    check(sha(parent) == PARENT, 'parent cache release')
    cache = {v:load_cache(v, read(parent)['views'][v]) for v in ('clean','crf32')}
    splits = populations(cache['clean'][0], cache['crf32'][0])
    summary, models = read(OUT/'summary.json'), read(OUT/'models.json')
    with np.load(OUT/'scores.npz', allow_pickle=False) as predicted:
        cells = {tag:verify(tag, models[tag], predicted, cache, splits, summary[tag])
                 for tag in ('shared_D_joint','shared_F_joint')}
    check(snapshot() == rev and read(stamp) == receipt, 'release changed')
    count = sum(q[v]['n_scores'] for q in cells.values() for v in ('clean','crf32'))
    check(count == 68202, 'coverage')
    free(OUT, 1 << 20)
    pin(OUT/'check.json', dict(verified=True, commit=rev['commit'], archive=rev['archive_sha256'],
        parent=PARENT, bank_receipt=sha(stamp), cells=cells, n_scores=count, refit=False,
        rule='NumPy, all raw residuals, ID aligned, shared D/F joint only; clean true cuts 51 and 11.'))
    print('verified', count, sha(OUT/'check.json'))


if __name__ == '__main__':
    main()
