"""CPU replay on frozen B6 tensors. The only fitted rows are training reals."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fit_real(z, p, original, cfg):
    """Return portable parameters. PRESS residuals condition on fixed scaling."""
    eps = cfg['floor']

    def center(x):
        return x.mean(0), np.maximum(x.std(0), eps)

    zm, zs = center(z)
    pm, ps = center(p)
    x, y = (z - zm) / zs, (p - pm) / ps
    n, d = x.shape
    gram = x.T @ x + n * cfg['ridge'] * np.eye(d)
    projection = np.linalg.solve(gram, x.T)
    coef = projection @ y
    leverage = 1 / n + np.einsum('ij,ji->i', x, projection)
    require(np.all(leverage < 1), 'Invalid ridge leverage')
    loo = (y - x @ coef) / (1 - leverage[:, None])
    rm, rs = center(log_energy(loo))
    dm, ds = center(log_energy(y * n / (n - 1)))
    om, os = center(original)
    return dict(zm=zm, zs=zs, pm=pm, ps=ps, coef=coef, rm=rm, rs=rs,
                dm=dm, ds=ds, om=om, os=os, weight=cfg['weight'])


def log_energy(x):
    return np.log(np.maximum(np.mean(x ** 2, axis=-1), 1e-30))


def predict(z, p, original, fit):
    x = (z - fit['zm']) / fit['zs']
    y = (p - fit['pm']) / fit['ps']
    base = (original - fit['om']) / fit['os']
    r = (log_energy(y - x @ fit['coef']) - fit['rm']) / fit['rs']
    d = (log_energy(y) - fit['dm']) / fit['ds']
    return dict(original=original, residual=r, center=base + fit['weight'] * d,
                conditional=base + fit['weight'] * r)


def load_cell(root, cell, source, cfg):
    folder = root / 'models' / cell
    item = source['models'][cell]
    arrays = {}
    for stage in ('train', 'heldout'):
        receipt = json.loads((folder / (stage + '.json')).read_text())
        path = folder / (stage + '.npz')
        require(receipt['cell'] == cell and receipt['input_sha256'] == cfg['inputs_sha256']
                and receipt['checkpoint_sha256'] == item['checkpoint_sha256']
                and receipt['data_sha256'] == sha(path), f'{cell} {stage} provenance')
        with np.load(path, allow_pickle=False) as data:
            arrays.update({k: v.astype(float) for k, v in data.items()})
    require(all(np.isfinite(v).all() for v in arrays.values()), 'Nonfinite inputs')
    for axis in ('cal', 'dev'):
        require(np.array_equal(arrays[axis + '_indices'], source[axis]), axis)
    labels = np.asarray(item['labels'])
    require(np.array_equal(arrays['indices'], item['train'])
            and np.bincount(labels).tolist() == [399, 399]
            and len(set(item['train'] + source['cal'] + source['dev'])) == 798 + 400 + 2979,
            'Split or label mismatch')
    real = labels == 0
    fit = fit_real(*(arrays[k][real] for k in ('Z', 'P', 'O')), cfg)
    return [predict(*(arrays[k + '_' + axis] for k in ('Z', 'P', 'O')), fit)
            for axis in ('cal', 'dev')]


def measure(cal, dev, position, seen, rank):
    # The interpolation diagnostic uses development reals only here.
    values = dev[position[[0, seen, 3 - seen]]]
    require(np.isfinite(values).all() and np.isfinite(cal).all(), 'Nonfinite outputs')
    decisions = values > np.sort(cal)[-rank]
    real = values[0]
    mass = len(real) * .05
    cut = np.sort(real)[-int(np.ceil(mass))]
    fraction = (mass - (real > cut).sum()) / (real == cut).sum()
    matched = (values[2] > cut) + fraction * (values[2] == cut)
    return np.vstack([decisions, matched])


def run(root, cfg):
    require(sha(root / 'inputs.json') == cfg['inputs_sha256']
            and sha(root / 'analysis.json') == cfg['analysis_sha256'], 'B6 version')
    source = json.loads((root / 'inputs.json').read_text())
    layout = np.array(source['layouts'][cfg['panel']])
    dev = np.asarray(source['dev'])
    pos = np.searchsorted(dev, layout)
    require(layout.shape == (3, 989) and np.unique(pos).size == layout.size
            and np.array_equal(dev[pos], layout), 'Panel roles')
    outputs = {}
    for arm in ('i1d1', 'i1d0'):
        for seen, direction in enumerate(('H', 'W'), 1):
            cells = [load_cell(root, f'{s}-{direction}-{arm}-D', source, cfg)
                     for s in cfg['seeds']]
            scores = {}
            for method in cells[0][0]:
                scores[method] = np.stack([measure(c[method], d[method], pos, seen, cfg['rank'])
                                           for c, d in cells])
            avg = [np.mean([pair[j]['original'] for pair in cells], axis=0) for j in (0, 1)]
            scores['ensemble14'] = measure(*avg, pos, seen, cfg['rank'])[None]
            outputs[arm, direction] = scores
    return summarize(outputs, cfg)


def summarize(outputs, cfg):
    rng = np.random.default_rng(cfg['random_seed'])
    weights = [rng.multinomial(n, np.full(n, 1 / n), size=cfg['draws']) / n
               for n in (989, len(cfg['seeds']))]
    names = ('fpr', 'seen', 'held', 'equal5_held')

    def paired(delta):
        by_seed = weights[0] @ delta.T
        draws = (by_seed * weights[1]).sum(1) if delta.shape[0] > 1 else by_seed[:, 0]
        return dict(mean=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())

    report = {}
    interaction = []
    for arm in ('i1d1', 'i1d0'):
        for direction in ('H', 'W', 'macro'):
            a, b = outputs[arm, 'H'], outputs[arm, 'W']
            data = ({k: (a[k] + b[k]) / 2 for k in a} if direction == 'macro'
                    else outputs[arm, direction])
            base = data['original']
            row = {}
            for method, v in data.items():
                entry = dict(zip(names, v.mean(axis=(0, 2)).tolist()))
                entry['delta_held'] = paired(v[:, 2] - base[:, 2])
                if direction != 'macro' and method != 'ensemble14':
                    d = v[:, 2] - base[:, 2]
                    entry.update(rescued=int((d > 0).sum()), lost=int((d < 0).sum()),
                                 delta_per_seed=d.mean(1).tolist())
                row[method] = entry
            row['conditional_minus_center'] = paired(data['conditional'][:, 2] - data['center'][:, 2])
            if direction == 'macro':
                interaction.append(data['conditional'][:, 2] - base[:, 2])
            report[arm + '/' + direction] = row
    report['interaction'] = paired(interaction[0] - interaction[1])
    return report


if __name__ == '__main__':
    config, revision = Path(sys.argv[1]), sys.argv[2]
    cfg = json.loads(config.read_text())
    result = run(Path(cfg['source']), cfg)
    print(json.dumps(dict(commit=revision, config_sha256=sha(config), code_sha256=sha(Path(__file__)),
                          config_path=str(config), numpy=np.__version__, run=cfg['run'],
                          results=result), allow_nan=False, indent=2))
