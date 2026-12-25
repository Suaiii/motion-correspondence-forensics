"""Univariate association checks on raw RGB metadata and actual residuals, not detector reliance."""
import json
import numpy as np
import torch
from material import DATA, ROOT, DEV, CLEAN, load_material, name, pin, snapshot
from rates import REAL, SEEN, evaluate, cutoffs


def pixel_summaries(x):
    a = x[:,1:,3].double()
    b = a[:,:,1:-1,1:-1]
    border = (a.sum((2,3)) - b.sum((2,3))) / 52
    mass = a.mean((2,3))
    return torch.stack([mass.mean(1), mass.amin(1), (mass==0).any(1).double(),
                        (border-b.mean((2,3))).mean(1), a.std((2,3),unbiased=False).mean(1)],1)


def probes():
    rows, data = load_material()
    labels = np.array([name(x) for x in rows.values()])
    split = np.array([x['split'] for x in rows.values()])
    columns = {f:np.array([float(x[f]) for x in rows.values()]) for f in
               ['mean_motion','dark_border_gap','repeated_224','cut_proxy']}
    extra = torch.cat([pixel_summaries(x) for x in data['residual'].split(256)]).numpy().T
    columns.update(zip(('grid_mass','grid_min','grid_zero','grid_edge_minus_interior','grid_std'),extra))
    results = {}
    for k,a in columns.items():
        means = {s:float(a[(split=='train') & (labels==s)].mean()) for s in (REAL, SEEN)}
        direction = 1 if means[SEEN] >= means[REAL] else -1
        x = direction*a
        cal = cutoffs(x[split=='calibration'])
        scores = evaluate(x[split==DEV],labels[split==DEV],cal)
        results[k] = dict(train_mean=means, direction=direction, **scores)
        print(k, *(round(z,4) for z in [scores['source'][SEEN]['auc'],scores['seen'],
              scores['auc'],scores['recall'],scores['fpr']]), flush=True)
    pin(ROOT/'control/shortcut.json',dict(clean=CLEAN, code=snapshot()['commit'],results=results,
                                         orientation='train class means',verified=True))


if __name__ == '__main__':
    torch.set_num_threads(1)
    probes()
