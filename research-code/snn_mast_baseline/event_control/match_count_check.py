"""CPU audit of Bank4 count readouts using one 17-level conversion per frame.

No imports from the training, tick encoder, or production scoring implementations.
Torch is only used to deserialize CPU cache tensors via the prior audit helpers.
"""
import os
import numpy as np
import match_bank_check as audit
from common import ROOT, check, free, pin, read, sha, snapshot

OUT = audit.OUT.parent / 'bank4'
STAMP = 'dd21122640e71c7fdb4860a37576ee7834ff5c962aaab0bb08855b11bedd7e3f'
MODES = ('D', 'Z', 'F')


def count_map(raw, mode):
    x = np.asarray(raw, dtype=np.float64)
    check(mode in MODES and x.shape[1:] == (8,7,14,14) and np.isfinite(x).all(), 'input')
    drive = x / (1. + x)
    check(drive.min() >= 0. and drive.max() <= 1., 'shared input range')
    check(not drive[:,0].any() and not drive[:,1,(4,6)].any(), 'temporal padding')
    if mode == 'F':
        return drive
    # The model's four ticks are not four observations. Compute one count directly,
    # keeping only the fractional remainder between frames for D.
    mem = np.zeros_like(drive[:,0])
    result = np.empty_like(drive)
    for t in range(8):
        charge = 16. * drive[:,t]
        if mode == 'D':
            charge += mem * .5
        count = np.clip(np.floor(charge + .5), 0., 16.)
        mem = charge - count
        result[:,t] = count / 16.
    return result


def features(raw, mode):
    z = count_map(raw, mode)
    mean = z.mean(axis=(-2,-1))
    v = z - mean[...,None,None]
    var = np.square(v).mean(axis=(-2,-1))
    parts = [np.concatenate((mean, np.sqrt(var)), axis=-1).reshape(len(z),112)]
    # Normalizing already centered maps is equivalent to centering normalized maps.
    # Spatial neighbors keep whole-frame centering even when borders are omitted.
    centered = v[:,2:]
    denom = np.sqrt(var[:,2:] + .02**2)[...,None,None]
    for a in (centered, centered / denom):
        for left, right in ((a,a), (a[:,:-1],a[:,1:]),
                            (a[:,:,:,:-1],a[:,:,:,1:]), (a[...,:-1],a[...,1:])):
            pairs = np.einsum('btihw,btjhw->btij',left,right) / (left.shape[-2]*left.shape[-1])
            parts += [op(pairs, axis=1).reshape(len(z),49) for op in (np.mean,np.std)]
    return np.concatenate(parts, axis=1)


def verify_fit(design, x, z, y, known):
    mu, sigma, w = known
    mu_err = float(np.max(np.abs(x.mean(0) - mu)))
    sd_err = float(np.max(np.abs(np.maximum(x.std(0),1e-6) - sigma)))
    check(max(mu_err,sd_err) < 1e-11, 'training scaler')
    diff = np.exp(-np.logaddexp(0.,-z)) - y
    grad = np.einsum('ij,i->j', design, diff) / len(y) + .001*w[:-1]
    residual = float(max(abs(diff.mean()),np.max(np.abs(grad))))
    check(residual < 1e-8, 'logistic gradient')
    return dict(n=len(y), max_gradient=residual, max_mean_error=mu_err,
                max_scale_error=sd_err, calibration=1000)


def verify(mode, models, prediction, caches, split, summary):
    tag = mode + '_count'
    mu, sigma, w = [np.asarray(p, dtype=np.float64) for p in models[tag]]
    check(mu.shape == sigma.shape == (896,) and w.shape == (897,) and (sigma >= 1e-6).all(), 'readout')
    source, bins, train, cal, dev = split
    result = {}
    for view, key in [('clean','ids'), ('crf32','cids')]:
        rows, raw = caches[view]
        keys = prediction[key].tolist()
        index = {i:j for j,i in enumerate(rows)}
        check(len(keys) == len(set(keys)) and set(keys) == index.keys(), 'score ID population')
        saved = dict(zip(keys, prediction[tag+'_'+view], strict=True))
        before = np.asarray([saved[i] for i in rows])
        vals = np.empty((len(rows),896))
        for start in range(0,len(rows),80):
            vals[start:start+80] = features(raw[start:start+80], mode)
        design = (vals - mu) / sigma
        z = np.einsum('ij,j->i', design, w[:-1]) + w[-1]
        delta = float(np.max(np.abs(z - before)))
        check(delta < 1e-8, (tag,view,'logit mismatch',delta))
        by_id = dict(zip(rows,z))
        if view == 'clean':
            cc = sorted(float(by_id[i]) for i in cal)
            old = sorted(saved[i] for i in cal)
            cuts = [cc[-51], cc[-11]]
            previous = [old[-51], old[-11]]
            ix = [index[i] for i in train]
            y = np.array([int(source[i] != audit.REAL) for i in train])
            result['fit'] = verify_fit(design[ix], vals[ix], z[ix], y, (mu,sigma,w))
        flips = [int(((z > c) != (before > o)).sum()) for c,o in zip(cuts, previous)]
        check(not any(flips), 'changed decision')
        panel = dev if view == 'clean' else list(rows)
        q = audit.evaluate(by_id, panel, source, bins, cuts, summary[tag][view])
        result[view] = dict(**q, max_abs=delta, flips=flips, n_scores=len(z), n_dev=len(panel))
        print(tag, view, len(z), delta, flips, q['recall'], q['fpr'], flush=True)
    return result


def main():
    check(os.environ.get('CUDA_VISIBLE_DEVICES','') == '', 'CPU only')
    free(OUT, 1 << 20)
    version = snapshot()
    stamp = OUT / 'receipt.json'
    receipt = read(stamp)
    check(sha(stamp) == STAMP and receipt['verified'] and receipt['task'] == 'bank4' and
          receipt['protocol'] == sha(audit.DOC/'BANK4.md') and receipt['settings'] == sha(audit.DOC/'bank4.json') and
          receipt['bank3_parent'] == sha(OUT.parent/'bank3/receipt.json'), 'Bank4 release')
    for key, file in [('models','models.json'), ('scores','scores.npz'), ('summary','summary.json')]:
        check(sha(OUT/file) == receipt['files'][key], 'upstream '+key)
    parent = ROOT / 'control/full/receipt.json'
    check(sha(parent) == audit.PARENT, 'parent cache release')
    cache = {v:audit.load_cache(v, read(parent)['views'][v]) for v in ('clean','crf32')}
    split = audit.populations(cache['clean'][0], cache['crf32'][0])
    summary, models = read(OUT/'summary.json'), read(OUT/'models.json')
    with np.load(OUT/'scores.npz', allow_pickle=False) as predicted:
        cells = {mode+'_count':verify(mode, models, predicted, cache, split, summary) for mode in MODES}
    check(snapshot() == version and sha(stamp) == STAMP, 'release changed')
    count = sum(q[v]['n_scores'] for q in cells.values() for v in ('clean','crf32'))
    check(count == 102303 and count*8*7*196 == receipt['count_checked'], 'coverage')
    free(OUT, 1 << 20)
    pin(OUT/'check.json', dict(verified=True, commit=version['commit'], archive=version['archive_sha256'],
        parent=audit.PARENT, bank_receipt=STAMP, cells=cells, n_scores=count, refit=False,
        rule='NumPy, all raw residuals. D/Z one 17-level charge per frame with 0.5/0 carry; F direct. '
             'Count readouts only. ID aligned, clean true cuts 51 and 11.'))
    print('verified', count, sha(OUT/'check.json'))


if __name__ == '__main__':
    main()
