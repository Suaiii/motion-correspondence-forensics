"""Small paired detector on B4's seven-channel input, no reference video at inference."""
import json
from pathlib import Path
import sys

import numpy as np

from real_residual import measure, require, sha


def lag_features(x):
    # [batch, time, channel, position]. Subtract the chance spatial overlap.
    a = x - x.mean(-1, keepdims=True)
    _, t, c, n = a.shape
    gram = lambda u, v: (u @ v.swapaxes(-1, -2)).mean(1) / n
    same = gram(a, a)
    lag = gram(a[:, :-1], a[:, 1:])
    summed = a.sum(1, keepdims=True)
    other = (gram(summed, summed) - t * same) / (t * (t - 1))
    return np.stack([same, lag, same - other], axis=1).reshape(len(x), 3 * c * c)


def describe(grid, cfg):
    require(grid.ndim == 5 and grid.shape[1:] == (8, 7, 14, 14)
            and np.isfinite(grid).all(), 'Expected finite B4 input')
    a = grid[:, 2:].reshape(len(grid), 6, 7, 196).astype(np.float64)
    mean, std = a.mean(-1), a.std(-1)
    x = (a - mean[..., None]) / np.maximum(std[..., None], 1e-8)
    moments = np.concatenate([mean, std, (x**3).mean(-1), (x**4).mean(-1)], axis=2)
    spikes = (x > cfg['threshold']).astype(float)
    event = lag_features(spikes)
    return dict(event=event, continuous=lag_features(x), sync=event[:, :49],
                permuted=lag_features(spikes[:, cfg['permutation']]),
                amplitude=np.concatenate([moments.mean(1), moments.std(1)], axis=1))


def encode(grid, cfg):
    parts = [describe(grid[i:i+64], cfg) for i in range(0, len(grid), 64)]
    return {k: np.concatenate([block[k] for block in parts]) for k in parts[0]}


def paired_fit(real, fake, ridge):
    scale = np.maximum(np.concatenate([real, fake]).std(0), 1e-8)
    delta = (fake - real) / scale
    gram = delta.T @ delta / len(delta)
    return np.linalg.solve(gram + ridge * np.eye(len(gram)), delta.mean(0)) / scale


def detect(grid, model):
    """Score an array [N,8,7,14,14] using one exported head and its frozen cutoff."""
    x = describe(grid, model)[model['method']]
    score = x @ np.asarray(model['coefficients'])
    return score, score > model['cutoff']


def auc(a, b):
    ordered = np.sort(a)
    return float((np.searchsorted(ordered, b, 'left') +
                  np.searchsorted(ordered, b, 'right')).mean() / (2 * len(a)))


def inputs(cfg, old):
    import torch
    torch.set_num_threads(1)
    cache = Path(cfg['cache'])
    root = Path(cfg['paired'])
    path = Path(old['source'])
    require(sha(cache) == cfg['cache_sha256'] and sha(root/'inputs.json') == cfg['manifest_sha256']
            and sha(path/'inputs.json') == old['inputs_sha256'], 'Input version')
    source = json.loads((path/'inputs.json').read_text())
    manifest = json.loads((root/'inputs.json').read_text())
    require(manifest['views'] == cfg['views'] and sha(root/'paired.npy') == manifest['paired_sha256']
            and all(manifest[k] == source[k] for k in ('dev', 'cal')), 'Paired views')
    data = torch.load(cache, map_location='cpu', weights_only=True, mmap=True)
    rows, grid = data['rows'], data['residual'].numpy()
    dev, cal = np.asarray(source['dev']), np.asarray(source['cal'])
    views = np.load(root/'paired.npy', mmap_mode='r', allow_pickle=False)
    require(len(cal) == 400 and np.array_equal(grid[dev], views[0]), 'Original replay mismatch')
    panel = np.array(source['layouts']['989'])
    pos = np.searchsorted(dev, panel)
    require(np.array_equal(dev[pos], panel) and panel.shape == (3, 989), 'Row join')
    roles = ['real', 'HunyuanVideo', 'Wan2.1']
    require(all([rows[i]['archive_role'] for i in group] == roles
                and len({rows[i]['ancestor_id'] for i in group}) == 1 for group in panel.T)
            and all(rows[i]['archive_role'] == 'real' for i in cal), 'Role binding')
    train = {}
    for direction, role in zip(('H', 'W'), roles[1:]):
        ids = source['models'][f'101-{direction}-i1d1-D']['train']
        require(all(item['train'] == ids for name, item in source['models'].items()
                    if name.split('-')[1] == direction), 'Training row drift')
        a, b = [{rows[i]['ancestor_id']: i for i in ids if rows[i]['archive_role'] == r}
                for r in ('real', role)]
        require(len(a) == len(b) == 399 and a.keys() == b.keys(), 'Training pairs')
        train[direction] = np.array([[m[k] for k in sorted(a)] for m in (a, b)])
    groups = [np.unique(np.concatenate(list(train.values()))), cal, panel.ravel()]
    for key in ('ancestor_id', 'expected_sha256'):
        ids = [{rows[i][key] for i in g} for g in groups]
        require(sum(map(len, ids)) == len(set.union(*ids)), 'Cross-split overlap')
    return grid, views, train, cal, pos, source


def reference(old, source, direction, seen, pos):
    decisions = []
    for seed in old['seeds']:
        name = f'{seed}-{direction}-i1d1-D'
        folder = Path(old['source']) / 'models' / name
        receipt = json.loads((folder/'heldout.json').read_text())
        require(receipt['cell'] == name and receipt['data_sha256'] == sha(folder/'heldout.npz')
                and receipt['input_sha256'] == old['inputs_sha256'], 'Reference identity')
        with np.load(folder/'heldout.npz', allow_pickle=False) as a:
            require(all(a[k+'_indices'].tolist() == source[k] for k in ('dev', 'cal')), 'Score join')
            decisions.append(measure(a['O_cal'], a['O_dev'], pos, seen, old['rank']))
    return np.stack(decisions)


def run(cfg, old):
    grid, views, train, cal, pos, source = inputs(cfg, old)
    output, models, votes = {}, {}, {}
    ix = np.unique(np.r_[train['H'].flatten(), train['W'].flatten(), cal])
    features = encode(grid[ix], cfg)
    for seen, direction in enumerate(('H', 'W'), 1):
        base = reference(old, source, direction, seen, pos)
        votes[direction] = {'original_head': base[:, 2]}
        output[direction] = {'baseline': base.mean((0, 2)).tolist()}
        for method, matrix in features.items():
            a, b = matrix[np.searchsorted(ix, train[direction])]
            w = paired_fit(a, b, cfg['ridge'])
            scores = matrix[np.searchsorted(ix, cal)] @ w
            models[direction, method] = dict(method=method, threshold=cfg['threshold'],
                permutation=cfg['permutation'], coefficients=w.tolist(), cutoff=float(np.sort(scores)[-cfg['rank']]))
    for view, values in zip(cfg['views'], views):
        encoded = encode(values, cfg)
        for seen, direction in enumerate(('H', 'W'), 1):
            row = {}
            for method, matrix in encoded.items():
                model = models[direction, method]
                score = matrix @ model['coefficients']
                sub = score[pos[[0, seen, 3-seen]]]
                require(np.isfinite(score).all(), 'Nonfinite scores')
                hits = sub > model['cutoff']
                equal = measure(np.array([model['cutoff']]), score, pos, seen, 1)[3]
                row[method] = dict(fpr=float(hits[0].mean()), seen=float(hits[1].mean()),
                    held=float(hits[2].mean()), equal5=float(equal.mean()), auc=auc(sub[0],sub[2]))
                if view == 'original':
                    votes[direction][method] = hits[2][None].astype(float)
                    if method == 'event':
                        replay = detect(values[:20], json.loads(json.dumps(model)))
                        np.testing.assert_allclose(replay[0], score[:20], atol=1e-9, rtol=1e-9)
                        require(np.array_equal(replay[1], score[:20] > model['cutoff']), 'Export mismatch')
            output[direction][view] = row
    rng = np.random.default_rng(cfg['random_seed'])
    aw, sw = [rng.multinomial(n, np.full(n, 1/n), size=cfg['draws']) / n for n in (989,14)]
    macro = {k: (v + votes['W'][k]) / 2 for k, v in votes['H'].items()}
    effects = {}
    for method, held in macro.items():
        delta = macro['event'] - held
        draws = aw @ delta.T
        if delta.shape[0] > 1:
            draws = (draws * sw).sum(1)
        effects[method] = dict(mean=float(delta.mean()), ci95=np.quantile(draws,[.025,.975]).tolist())
    return dict(metrics=output, event_minus=effects,
                heads={f'{d}_{m}': model for (d, m), model in models.items()})


if __name__ == '__main__':
    config, rev = Path(sys.argv[1]), sys.argv[2]
    result = run(json.loads(config.read_text()), json.loads(config.with_name('config.json').read_text()))
    print(json.dumps(dict(commit=rev, config=str(config), sha256=sha(config), code=sha(Path(__file__)),
                          numpy=np.__version__, **result), allow_nan=False, indent=2))
