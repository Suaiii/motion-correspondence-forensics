"""B R0: refit the original relation head on aligned and sham structural planes."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from bottleneck_refit import digest, features, fit, require
from coverage_train import save_json
from input_train import load


def main(root, config):
    start = time.monotonic()
    cfg = json.loads(config.read_bytes())
    torch.set_num_threads(2)
    scores, runs = {}, {}
    for variant in ('E1', 'S'):
        panels, train, y, weights = load(root, cfg, variant)
        weights = weights/len(y)
        require(abs(weights.sum()-1) < 1e-10 and abs(weights@y-.5) < 1e-10, 'balance')
        for arm in ('D', 'F'):
            key = f'{variant}_R0_{arm}'
            for view, idx in [('clean', 'ids'), ('crf32', 'cids')]:
                ids, raw = panels[view]
                require(np.array_equal(scores.setdefault(idx, ids), ids), 'shared roster')
                print(key, view, len(raw), flush=True)
                x = np.concatenate([features(chunk.numpy(), arm) for chunk in raw.split(96)])
                if view == 'clean':
                    (mu, sd, beta), info = fit(x[train], y, weights)
                    out = Path(key+'.npz')
                    np.savez(out, mu=mu, sd=sd, beta=beta, train=ids[train], sample_weight=weights)
                    runs[key] = dict(info, model=digest(out))
                logits = ((x-mu)/sd)@beta[:-1]+beta[-1]
                require(np.isfinite(logits).all(), 'finite')
                scores[key+'_'+view] = logits
            print('complete', key, flush=True)
    np.savez('scores.npz', **scores)
    path = Path('receipt.json')
    save_json(path, dict(verified=True, runs=runs, config=digest(config), script=digest(Path(__file__)),
                         motion=digest(root/cfg['run']/'motion2/receipt.json'),
                         scores=digest(Path('scores.npz')), seconds=time.monotonic()-start))
    print('verified', digest(path), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
