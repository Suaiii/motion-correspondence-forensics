"""Independently audit full-panel AUROC and exact error-transition counts."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ar1_panel import ARMS, VIEWS, load_panel
from ar1_run import RUN
from ar1_verify import COEFFICIENTS, comparison, endpoint
from core import ROLES, read, report, require, sha

TRANSITIONS = ('stable_error', 'corrected', 'new_error', 'stable_correct')


def weighted_auc(real, fake, draws):
    """Calculate the probability of a higher positive score, giving ties half weight."""
    score = np.concatenate((real, fake))
    order = np.argsort(score, kind='stable')
    sorted_scores = score[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    width = len(real)
    columns = order % width
    negatives = (order < width)
    output = np.empty(len(draws), dtype=np.float64)
    for at in range(0, len(draws), 64):
        weights = draws[at:at+64, columns]
        counts_real = np.add.reduceat(weights * negatives, boundaries, axis=1)
        counts_fake = np.add.reduceat(weights * ~negatives, boundaries, axis=1)
        lower_real = np.cumsum(counts_real, axis=1) - counts_real
        output[at:at+64] = np.sum(counts_fake * (2*lower_real + counts_real), axis=1) / (2*width**2)
    return output


def transition_counts(before, after, cut, positive):
    clean_correct = (before > cut) == positive
    encoded_correct = (after > cut) == positive
    return np.bincount(2*clean_correct + encoded_correct, minlength=4)


def aggregate(values, seed_weights):
    points = values[:, 0]
    draws = np.einsum('ds,sd->d', seed_weights, values[:, 1:])/len(points)
    return dict(point=float(points.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


def verify(config_path, primary_path, output):
    start = perf_counter()
    cfg, primary = read(config_path), read(primary_path)
    config_sha = sha(config_path)
    seeds, draws = cfg['seeds'], cfg['bootstrap_draws']
    require(primary['config_sha256'] == config_sha and primary['seeds'] == seeds
            and primary['draws'] == draws == 4000, 'Wrong primary result')
    _, _, panels, _ = load_panel(cfg)
    expected = panels['993']['indices']
    results = {}
    for panel, data in panels.items():
        groups = data['groups']
        indices = np.array([[group[role] for _, group in sorted(groups.items())] for role in ROLES])
        rows = np.searchsorted(expected, indices)
        require(np.array_equal(expected[rows], indices), 'Full-panel ordering mismatch')
        n = len(groups)
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        ancestors = np.vstack((np.ones(n, dtype=np.int64), rng.multinomial(n, np.full(n, 1/n), draws)))
        rng.multinomial(400, np.full(400, 1/400), draws)
        seed_weights = rng.multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), draws)
        aucs, counts = [], {}
        max_error = 0.
        transition_checks = 0
        summary = primary['panels'][panel]
        for si, seed in enumerate(seeds):
            seed_auc = []
            for arm in ARMS:
                logits, cal = endpoint(RUN/'score-full'/f'{seed}-{arm}.npz', expected, config_sha)
                values = logits[rows]
                seed_auc.append(np.array([[weighted_auc(values[0,:,v], values[j,:,v], ancestors)
                                           for j in (1, 2)] for v in range(3)]))
                for alpha, rank in (('0.05', 21), ('0.01', 5)):
                    cut = np.sort(cal)[-rank]
                    for v, view in enumerate(VIEWS[1:], 1):
                        for j, role in enumerate(ROLES):
                            found = transition_counts(values[j,:,0], values[j,:,v], cut, bool(j))
                            require(found.sum() == n, 'Transition counts lost rows')
                            prefix = f'{view}/{alpha}/frozen/{role}'
                            for key, count in zip(TRANSITIONS, found, strict=True):
                                supplied = summary[f'{prefix}/{key}'][arm]['by_seed'][si]
                                max_error = max(max_error, abs(count/n - supplied))
                                transition_checks += 1
                            total = counts.setdefault(f'{prefix}/{arm}', np.zeros(4, dtype=np.int64))
                            total += found
            aucs.append(seed_auc)
        a = np.asarray(aucs)
        generator_auc = {}
        auc_checks = 0
        for v, view in enumerate(VIEWS):
            for suffix, values in [('macro', a[:,:,v].mean(axis=2))] + (
                    [('macro/loss', (a[:,:,0] - a[:,:,v]).mean(axis=2))] if v else []):
                for term, coeff in COEFFICIENTS.items():
                    estimate = np.einsum('a,sad->sd', coeff, values)
                    max_error = max(max_error, comparison(
                        estimate, seed_weights, summary[f'{view}/auc/{suffix}'][term]))
                    auc_checks += 1
            generator_auc[view] = {role: {
                arm: aggregate(a[:,j,v,k], seed_weights) for j,arm in enumerate(ARMS)}
                for k,role in enumerate(ROLES[1:])}
        require(max_error < 1e-12, f'Independent AUROC or transition check disagrees on {panel}: {max_error:g}')
        results[panel] = dict(ancestors=n, max_difference=max_error, auc_checks=auc_checks,
            transition_checks=transition_checks,
            transition_totals={k:dict(zip(TRANSITIONS, m.tolist(), strict=True)) for k,m in counts.items()},
            generator_auroc=generator_auc)
    report(output, dict(config_sha256=config_sha, primary_sha256=sha(primary_path),
                        panels=results, cpu_wall_s=perf_counter()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.config, args.summary, args.output)
