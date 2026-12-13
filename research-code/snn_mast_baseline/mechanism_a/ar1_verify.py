"""Independently verify A-R1 operating-point measures from sealed score files."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ar1_panel import ARMS, VIEWS, load_panel
from ar1_run import RUN
from core import ROLES, read, report, require, sha

COEFFICIENTS = {
    **{arm: tuple(int(j == i) for j in range(4)) for i, arm in enumerate(ARMS)},
    'discrete_at_i1': (1, -1, 0, 0),
    'discrete_at_i0': (0, 0, 1, -1),
    'integration_at_d1': (1, 0, -1, 0),
    'integration_at_d0': (0, 1, 0, -1),
    'interaction': (1, -1, -1, 1),
    'system_i1d1_vs_i0d0': (1, 0, 0, -1),
}


def endpoint(path, expected, config_sha):
    receipt = read(path.with_suffix('.json'))
    require(receipt['config_sha256'] == config_sha and receipt['artifact_sha256'] == sha(path)
            and receipt['max_clean_replay'] <= 1e-5 and receipt['zero_threshold_flips'],
            'Unsealed or failed full-panel endpoint')
    with np.load(path, allow_pickle=False) as raw:
        ids, logits, cal = (raw[k] for k in ('indices', 'logits', 'calibration'))
    require(np.array_equal(ids, expected) and logits.shape == (len(ids), 3)
            and cal.shape == (400,) and np.isfinite(logits).all() and np.isfinite(cal).all(),
            'Malformed or reordered full-panel endpoint')
    for tag, rank in (('0.05', 21), ('0.01', 5)):
        require(np.sort(cal)[-rank] == receipt['thresholds'][tag], 'Frozen cutoff differs')
    return logits, cal


def counts(scores, cuts, weights):
    """Count threshold decisions by summing weights in score order."""
    order = np.argsort(scores, kind='stable')
    count = np.searchsorted(scores[order], cuts, side='right')
    cdf = np.cumsum(weights[:, order], axis=1, dtype=np.int64)
    below = np.where(count > 0, cdf[np.arange(len(cuts)), np.maximum(0, count-1)], 0)
    return (weights.shape[1]-below)/weights.shape[1]


def operating(logits, cal, weights, cal_weights):
    out = {}
    sort_cal = np.argsort(cal, kind='stable')
    cdf = np.cumsum(cal_weights[:, sort_cal], axis=1, dtype=np.int64)
    for alpha, rank in (('0.05', 21), ('0.01', 5)):
        fixed = np.full(len(weights), cal[sort_cal[-rank]])
        recal = cal[sort_cal[np.argmax(cdf >= 401-rank, axis=1)]]
        for mode, cuts in (('frozen', fixed), ('recalibrated', recal)):
            view_rates = [np.stack([counts(row, cuts, weights) for row in logits[:, :, v]])
                          for v in range(3)]
            for v, view in enumerate(VIEWS):
                values = view_rates[v]
                prefix = f'{view}/{alpha}/{mode}'
                for j, role in enumerate(ROLES):
                    out[f'{prefix}/{role}'] = values[j]
                out[f'{prefix}/macro'] = values[1:].mean(axis=0)
                if v:
                    loss = (values-view_rates[0]) * np.array([1,-1,-1])[:, None]
                    for j, role in enumerate(ROLES):
                        out[f'{prefix}/{role}/loss'] = loss[j]
                    out[f'{prefix}/macro/loss'] = loss[1:].mean(axis=0)
    return out


def comparison(values, weights, supplied):
    points = values[:, 0]
    intervals = np.quantile(np.einsum('ds,sd->d', weights, values[:, 1:])/len(points), [.025,.975])
    expected = (points.mean(), intervals, points,
                [np.delete(points, j).mean() for j in range(len(points))])
    keys = ('point', 'ci95', 'by_seed', 'leave_one_out')
    return max(float(np.max(np.abs(np.asarray(supplied[key])-actual)))
               for key, actual in zip(keys, expected, strict=True))


def verify(config_path, primary_path, output):
    start = perf_counter()
    cfg, main = read(config_path), read(primary_path)
    config_sha = sha(config_path)
    seeds, draws = cfg['seeds'], cfg['bootstrap_draws']
    require(main['config_sha256'] == config_sha and draws == main['draws'] == 4000
            and seeds == main['seeds'] and len(seeds) == 14, 'Summary identity')
    _, _, panels, _ = load_panel(cfg)
    expected = panels['993']['indices']
    results = {}
    for n, panel in panels.items():
        groups = panel['groups']
        order = np.array([[g[role] for _, g in sorted(groups.items())] for role in ROLES])
        rows = np.searchsorted(expected, order)
        require(np.array_equal(expected[rows], order), 'Wrong paired panel rows')
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        def weights(size):
            return np.vstack((np.ones(size, dtype=np.int64),
                              rng.multinomial(size, np.full(size, 1/size), draws)))
        ancestors, calibration, seed_weights = weights(len(groups)), weights(400), weights(len(seeds))[1:]
        matrix = {}
        for seed in seeds:
            for arm in ARMS:
                logits, cal = endpoint(RUN/'score-full'/f'{seed}-{arm}.npz', expected, config_sha)
                matrix[seed, arm] = operating(logits[rows], cal, ancestors, calibration)
        max_error = 0.
        checks = 0
        for metric in matrix[seeds[0], ARMS[0]]:
            arms = np.asarray([[matrix[s, arm][metric] for s in seeds] for arm in ARMS])
            for term, coefficients in COEFFICIENTS.items():
                values = np.einsum('a,asd->sd', coefficients, arms)
                max_error = max(max_error, comparison(values, seed_weights, main['panels'][n][metric][term]))
                checks += 1
        require(max_error < 1e-12, f'Paired operating points differ on panel {n}: {max_error:g}')
        results[n] = dict(ancestors=len(groups), weighted_comparisons=checks, max_difference=max_error)
    report(output, dict(config_sha256=config_sha, summary_sha256=sha(primary_path),
                        panels=results, cpu_wall_s=perf_counter()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.config, args.summary, args.output)
