"""Analyze paired propagation errors using shared ancestor and seed draws."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze import inference, thresholds, ws
from ar1_panel import ARMS, VIEWS, array_sha, subset
from ar1_run import RUN, task_plan, verify_shard
from audit_primary import auc_rank
from core import ROLES, read, report, require, sha


def draw_weights(n, draws, rng):
    return (ws(n, draws, rng), ws(400, draws, rng),
            ws(14, draws, rng)[1:].T)


def weighted_rates(flags, weights):
    return np.einsum('ij,ij->i', flags, weights, dtype=np.int64) / weights.shape[1]


def decisions(original, encoded, cut, weight, positive):
    before = (original > cut[:, None]) == positive
    after = (encoded > cut[:, None]) == positive
    return {
        'new_error': weighted_rates(before & ~after, weight),
        'corrected': weighted_rates(~before & after, weight),
        'stable_correct': weighted_rates(before & after, weight),
        'stable_error': weighted_rates(~before & ~after, weight),
    }


def calculate(scores, calibration, weight, cal_weights):
    out = {}
    pos = np.arange(weight.shape[1])
    for v, view in enumerate(VIEWS):
        out[view, 'auc', 'macro'] = sum(
            auc_rank(scores[v, 0], scores[v, j], pos, pos, weight) for j in (1, 2)
        ) / 2
    for alpha, rank in ((.05, 21), (.01, 5)):
        fixed = np.full(len(weight), np.sort(calibration)[-rank])
        for calibration_mode, cut in (
            ('frozen', fixed), ('recalibrated', thresholds(calibration, cal_weights, alpha)),
        ):
            scope = f'{alpha}/{calibration_mode}'
            for v, view in enumerate(VIEWS):
                rates = [weighted_rates(row > cut[:, None], weight) for row in scores[v]]
                for role, x in zip(ROLES, rates, strict=True):
                    out[view, scope, role] = x
                out[view, scope, 'macro'] = (rates[1] + rates[2]) / 2
                if v == 0:
                    continue
                for j, role in enumerate(ROLES):
                    for key, x in decisions(scores[0, j], scores[v, j], cut, weight, bool(j)).items():
                        out[view, scope, f'{role}/{key}'] = x
                    sign = 1 if j == 0 else -1
                    loss = sign*(out[view, scope, role]-out['original', scope, role])
                    net = out[view, scope, f'{role}/new_error']-out[view, scope, f'{role}/corrected']
                    require(np.allclose(loss, net, rtol=0, atol=1e-12), 'Error categories do not reconcile')
                    out[view, scope, f'{role}/loss'] = loss
                out[view, scope, 'macro/loss'] = (
                    out[view, scope, f'{ROLES[1]}/loss'] + out[view, scope, f'{ROLES[2]}/loss']
                ) / 2
                out[view, 'auc', 'macro/loss'] = out['original','auc','macro']-out[view,'auc','macro']
    return out


def summarize(values, seeds, seed_weights):
    output = {}
    for key in values[seeds[0], ARMS[0]]:
        arms = {arm: np.stack([values[seed, arm][key] for seed in seeds]) for arm in ARMS}
        d11, d10, d01, d00 = (arms[arm] for arm in ARMS)
        terms = {
            **arms, 'discrete_at_i1': d11-d10, 'discrete_at_i0': d01-d00,
            'integration_at_d1': d11-d01, 'integration_at_d0': d10-d00,
            'interaction': d11-d10-d01+d00, 'system_i1d1_vs_i0d0': d11-d00,
        }
        output['/'.join(key)] = {name: inference(z, seed_weights) for name, z in terms.items()}
    return output


def main(config_path, output):
    start = perf_counter()
    config = read(config_path)
    require(read(RUN/'pilot.json')['pass'], 'No pilot admission')
    _, _, groups, _, all_ids = task_plan(config)
    from ar1_panel import load_panel
    _, _, panels, _ = load_panel(config)
    results = {}
    for n, panel in panels.items():
        order = sorted(panel['groups'])
        ix = np.asarray([[panel['groups'][a][r] for a in order] for r in ROLES], dtype='<i8')
        rng = np.random.default_rng(config['bootstrap_seed'])
        weights, cal_weights, seed_weights = draw_weights(len(order), config['bootstrap_draws'], rng)
        values = {}
        expected = np.asarray(sorted(i for a in all_ids for i in groups[a].values()), dtype='<i8')
        for seed in config['seeds']:
            for arm in ARMS:
                source = RUN/'score-full'/f'{seed}-{arm}.npz'
                meta = verify_shard(source.with_suffix('.json'), source, config_path)
                require(meta['indices_le_i64']==array_sha(expected), 'Endpoint panel does not cover the union')
                with np.load(source, allow_pickle=False) as f:
                    require(np.array_equal(f['indices'], expected), 'Reordered endpoint indices')
                    score = subset(f['indices'], f['logits'], ix.ravel()).reshape(3, len(order), 3).transpose(2,0,1)
                    values[seed,arm] = calculate(score, f['calibration'], weights, cal_weights)
        results[n] = summarize(values, config['seeds'], seed_weights)
    report(output, dict(config_sha256=sha(config_path), draws=config['bootstrap_draws'],
                        seeds=config['seeds'], panels=results, cpu_wall_s=perf_counter()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.config, args.output)
