"""CPU cross-check of balance1: rebuild the two rare-weighted heads from cached grids."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


SEALS = {
    'data/clean.pt': '138527c09555203cf9b53f893c313d4cec7b8c4ad6e081db236b214dc4386380',
    'data/crf32.pt': '0e075da1e2c1671bed836e842197f5a6cae7918a8d70f019d7dd3df4589397ae',
    'data/cohort.jsonl': '74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f',
    'balance1/scores.npz': '86e2c66f3d2a2184148614d1b68d1b2c0e53818db796be444ca050508e075e47',
    'balance1/models.json': '51e2a45a7b8a1f28ea1605c368e94a15ad56ba59928b1ecafb019aa20cb16c25',
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def features(x, arm):
    require(x.shape[1:] == (8, 7, 14, 14) and np.isfinite(x).all() and x.min() >= 0
            and not x[:, 0].any() and not x[:, 1, (4, 6)].any(), 'temporal shape or padding')
    z = x.astype(np.float64).reshape(len(x), 8, 7, 196)
    z /= 1 + z
    if arm == 'D':
        e = 0.
        for t in range(8):
            v = z[:, t]*16 + .5*e
            counts = np.minimum(np.maximum(np.floor(v+.5), 0), 16)
            e = v-counts
            z[:, t] = counts/16
    avg = z.mean(3, keepdims=True)
    dev = z.std(3, keepdims=True)
    parts = [np.concatenate([avg, dev], axis=2).reshape(len(x), -1)]

    def cross(a, b):
        a, b = [v.reshape(*v.shape[:3], -1) for v in (a, b)]
        grid = (a @ b.swapaxes(2, 3))/a.shape[-1]
        parts.extend([op(grid, axis=1).reshape(len(x), -1) for op in [np.mean, np.std]])

    maps = [((z-avg)/s)[:, 2:] for s in (1., np.sqrt(dev**2 + .0004))]
    for m in maps:
        a = m.reshape(-1, 6, 7, 14, 14)
        cross(a, a)
        cross(a[:, :-1], a[:, 1:])
        cross(a[:, :, :, :-1], a[:, :, :, 1:])
        cross(a[..., :-1], a[..., 1:])
    for m in maps:
        w = (2.**np.arange(5))[None, :, None, None]
        h = (m[:, :-1]*w).cumsum(1)/w.cumsum(1)
        diff = m[:, 1:]-h
        cross(diff, diff)
        cross(diff, h)
    return np.column_stack(parts)


def fit(x, y, w):
    mu, sd = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
    design = np.column_stack(((x-mu)/sd, np.ones(len(x))))
    beta = np.zeros(1289)
    reg = np.full_like(beta, .001)
    reg[-1] = 0
    for step in range(50):
        prob = 1/(1+np.exp(-design@beta))
        g = design.T@((prob-y)*w)+reg*beta
        err = float(abs(g).max())
        print('fit', step, 'max_gradient', err, flush=True)
        if err < 1e-9:
            return (mu, sd, beta), dict(steps=step, max_gradient=err)
        u = design*np.sqrt(w*prob*(1-prob))[:, None]
        beta -= np.linalg.solve(u.T@u + np.diag(reg), g)
    raise ValueError('fit failed to converge')


def main(root, dst):
    start = time.monotonic()
    torch.set_num_threads(1)
    files = {f: root/('snn_event_20261225_v1' if f.startswith('data/') else 'snn_event_match_20261226_v1')/f for f in SEALS}
    for key, path in files.items():
        require(digest(path) == SEALS[key], key)
    meta = {r['sample_id']: r for r in map(json.loads, files['data/cohort.jsonl'].read_text().splitlines())}
    heads = json.loads(files['balance1/models.json'].read_bytes())
    scores = np.load(files['balance1/scores.npz'], allow_pickle=False)
    data = {}
    for view, idx in [('clean', 'ids'), ('crf32', 'cids')]:
        pack = torch.load(files['data/'+view+'.pt'], weights_only=True, map_location='cpu', mmap=True)
        rows = pack['rows']
        ids = [r['sample_id'] for r in rows]
        fields = ['ancestor_id', 'split', 'generator', 'real_source', 'label', 'expected_sha256', 'native_pts']
        require(len(set(ids)) == len(rows) == len(pack['residual']) and ids == scores[idx].tolist(), 'score order')
        for i, r in zip(ids, rows, strict=True):
            for k in fields:
                require(json.dumps(r[k], sort_keys=True) == json.dumps(meta[i][k], sort_keys=True), view+':'+k)
        data[view] = pack['residual'].numpy()
        print('roster', view, len(rows), flush=True)
        if view == 'clean':
            tr = np.array([r['split'] == 'train' for r in rows])
            y = np.array([r['label'] for r in rows], dtype=float)[tr]
            motion = np.array([r['mean_motion'] for r in rows])[tr]
            low = (y == 0) & (motion <= np.quantile(motion[y == 0], .1))
            require(len(y) == 12000 and y.sum() == 6000 and low.sum() == 600, 'weighting')
            w = np.where(y, 1., np.where(low, 2.5, 5/6))/len(y)
    result = {}
    for arm in ['D', 'F']:
        tag = arm+'_trace_rare'
        for view, arr in data.items():
            print('encode', arm, view, len(arr), flush=True)
            x = np.concatenate([features(arr[j:j+96], arm) for j in range(0, len(arr), 96)])
            if view == 'clean':
                model, result[arm] = fit(x[tr], y, w)
                max_param = max(float(abs(a-b).max()) for a, b in zip(model, heads[tag], strict=True))
                result[arm]['max_parameter_delta'] = max_param
                require(max_param < 1e-8, 'parameters')
            mu, sd, beta = model
            logits = ((x-mu)/sd)@beta[:-1]+beta[-1]
            delta = float(abs(logits-scores[tag+'_'+view]).max())
            result[arm][view] = dict(n=len(logits), max_logit_delta=delta)
            print('check', arm, view, delta, flush=True)
            require(delta < 1e-8, 'logits')
    report = dict(verified=True, script=digest(Path(__file__)), inputs=SEALS, matches=result,
                  elapsed_s=round(time.monotonic()-start, 3), train=[6000, 6000], device='CPU')
    with dst.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print('verified', digest(dst))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
