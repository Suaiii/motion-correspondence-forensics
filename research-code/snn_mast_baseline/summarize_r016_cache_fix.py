"""Aggregate cache-repair experiments using shared held-out ancestor bootstrap draws."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_experts import read_scores, standardized
from paired_head_auc import auc_plan, weighted_auc
from run import digest


GENERATORS = ('HunyuanVideo', 'Wan2.1')


def frozen_cut(values, alpha):
    return np.sort(values)[math.ceil((1 - alpha) * len(values)) - 1]


def interval(values):
    return np.quantile(values, [.025, .975], axis=0).T.tolist()


def evaluate(keys, heads, groups, draws, seed):
    _, ancestors, splits, labels, generators, _ = zip(*keys)
    labels = np.asarray(labels, dtype=bool)
    splits = np.asarray(splits)
    generators = np.asarray(generators, dtype=object)
    cal = (splits == 'calibration') & ~labels
    test = (splits == 'development_test') & (~labels | np.isin(generators, groups))
    if (int(cal.sum()), int(test.sum())) != (400, 1000 * (1 + len(groups))):
        raise ValueError('unexpected calibration or evaluation row counts')
    fake = labels[test]
    generator = generators[test]
    unique, membership = np.unique(np.asarray(ancestors)[test], return_inverse=True)
    if len(unique) != 1000 or np.any(np.bincount(membership) != 1 + len(groups)):
        raise ValueError('expected a complete held-out pair or triplet for each ancestor')
    n = len(unique)
    rng = np.random.default_rng(seed)
    weights = np.vstack((np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1 / n), size=draws)))
    role_masks = {'fpr': ~fake, 'recall': fake, **{f'recall_{g}': generator == g for g in groups}}
    out, samples = {}, {}
    for name, full in heads.items():
        score = full[test]
        by_group = {}
        for g in groups:
            keep = ~fake | (generator == g)
            plan = auc_plan(score[keep], fake[keep], membership[keep])
            by_group[g] = np.concatenate([weighted_auc(plan, w) for w in np.array_split(weights, 12)])
        macro = np.stack(list(by_group.values())).mean(0)
        summary = dict(macro_auroc=float(macro[0]), macro_auroc_95=interval(macro[1:]),
                       generator_auroc={g: float(a[0]) for g, a in by_group.items()},
                       generator_auroc_95={g: interval(a[1:]) for g, a in by_group.items()}, working_points={})
        sampled = {'macro_auroc': macro, **{f'auroc_{g}': by_group[g] for g in groups}}
        for alpha in (.01, .05):
            cut = frozen_cut(full[cal], alpha)
            detected = score > cut
            point = dict(threshold=float(cut), calibration_fpr=float((full[cal] > cut).mean()))
            for metric, mask in role_masks.items():
                numerator = np.bincount(membership[mask & detected], minlength=n)
                denominator = np.bincount(membership[mask], minlength=n)
                if not np.all(denominator == denominator[0]) or denominator[0] < 1:
                    raise ValueError(f'inconsistent ancestor denominators: {metric}')
                rates = (weights.astype(float) @ numerator) / (n * denominator[0])
                point[metric] = float(rates[0])
                point[f'{metric}_95'] = interval(rates[1:])
                sampled[f'{alpha}:{metric}'] = rates
            summary['working_points'][str(alpha)] = point
        out[name] = summary
        samples[name] = sampled
    return dict(calibration_reals=int(cal.sum()), evaluation_ancestors=n,
                evaluation_reals=int((~fake).sum()), evaluation_fakes=int(fake.sum()),
                generators=list(groups), heads=out), samples


def difference(left, right):
    return {metric: dict(delta=float(values[0] - right[metric][0]),
                         paired_95=interval(values[1:] - right[metric][1:]))
            for metric, values in left.items()}


def read_training(directory, arm, *, require_shuffle=False):
    receipt_path = directory / f'{arm}.json'
    scores_path = directory / f'{arm}.jsonl'
    keys, scores = read_scores(scores_path)
    receipt = json.loads(receipt_path.read_text())
    if (receipt['updates'] != 3060 or not np.isfinite(receipt['train_auroc']) or
            [step['update'] for step in receipt['loss_history']] != [1, *range(100, 3061, 100)]):
        raise ValueError(f'incomplete training receipt: {receipt_path}')
    receipt['receipt_sha256'] = digest(receipt_path)
    receipt['scores_sha256'] = digest(scores_path)
    shuffled = None
    if require_shuffle:
        with scores_path.open() as stream:
            shuffled = np.array([json.loads(line)['shuffled_logit'] for line in stream])
        if len(shuffled) != len(scores) or not np.isfinite(shuffled).all():
            raise ValueError(f'incomplete shuffled scores: {scores_path}')
    return keys, scores, receipt, shuffled


def p1(root, config):
    result = {}
    for domain, (trained, groups) in config['p1_domains'].items():
        report = {}
        for seed in config['p1_seeds']:
            directory = root / 'p1' / domain / f'seed{seed}'
            keys, statistics, s_receipt, _ = read_training(directory, 'statistics')
            other_keys, semantic, x_receipt, _ = read_training(directory, 'semantic')
            expected_rows = 1197 if trained is None else 798
            if keys != other_keys or any(receipt['train_n'] != expected_rows or
                    receipt['seed'] != seed or receipt['train_generator'] != trained or
                    receipt['cal_n'] != 400 for receipt in (s_receipt, x_receipt)):
                raise ValueError(f'unexpected P1 split/seed/row match: {directory}')
            cal = np.asarray([(r[2] == 'calibration' and r[3] == 0) for r in keys])
            heads = dict(statistics=statistics, semantic=semantic,
                         equal_weight=.5 * (standardized(statistics, cal) + standardized(semantic, cal)))
            results, draws = evaluate(keys, heads, groups, config['bootstrap_draws'], config['bootstrap_seed'])
            results['paired_deltas'] = {
                f'{a}_minus_{b}': difference(draws[a], draws[b]) for a, b in
                (('equal_weight', 'statistics'), ('equal_weight', 'semantic'), ('statistics', 'semantic'))}
            results['training'] = dict(statistics=s_receipt, semantic=x_receipt)
            report[str(seed)] = results
        result[domain] = dict(training_generator=trained, evaluation_generators=groups, seeds=report)
    return result


def contrast(samples, coefficients):
    metrics = ('macro_auroc', *(m for m in samples[next(iter(samples))] if m.startswith('auroc_')))
    combined = {metric: sum(coefficient * samples[name][metric] for name, coefficient in coefficients.items())
                for metric in metrics}
    return {metric: dict(delta=float(values[0]), paired_95=interval(values[1:]))
            for metric, values in combined.items()}


def p2(root, config):
    keys, stats, stats_receipt, stats_shuffled = read_training(
        root / 'p1/same/seed17', 'statistics', require_shuffle=True)
    heads = dict(statistics=stats, statistics_shuffled=stats_shuffled)
    training = {}
    for label, spec in config['p2_arms'].items():
        other_keys, original, receipt, shuffled = read_training(root / 'p2' / label, spec['arm'], require_shuffle=True)
        if (keys != other_keys or receipt['seed'] != 17 or receipt['train_n'] != 1197 or
                receipt['cache_sha256'] != stats_receipt['cache_sha256'] or receipt['train_generator'] is not None or
                any(receipt[field] != spec[field] for field in ('depth', 'readout', 'bypass_transform')) or
                receipt['order_seed'] != config['order_seed']):
            raise ValueError(f'unexpected P2 protocol mismatch: {label}')
        heads[label] = original
        heads[f'{label}_shuffled'] = shuffled
        training[label] = receipt
    results, draws = evaluate(keys, heads, GENERATORS, config['bootstrap_draws'], config['bootstrap_seed'])
    decisions = {}
    for name, receipt in training.items():
        spec = config['p2_arms'][name]
        benchmark = difference(draws[name], draws['statistics'])['macro_auroc']
        order = difference(draws[name], draws[f'{name}_shuffled'])['macro_auroc']
        activity = receipt['block_nonzero']
        block_pass = None
        if spec['arm'].endswith('d1') and spec['depth'] > 0:
            block_pass = bool(activity and len(activity['train']) == 8 and all(rate > 0 for rate in activity['train']))
        eligible = spec['arm'].endswith('d1') and not spec['bypass_transform']
        decisions[name] = dict(statistics_delta=benchmark, macro_order_drop=order, block_pass=block_pass,
                               matches_statistics=benchmark['delta'] >= 0,
                               order_pass=order['delta'] >= config['minimum_shuffle_drop'], eligible=eligible,
                               qualifies=eligible and benchmark['delta'] >= 0 and
                               order['delta'] >= config['minimum_shuffle_drop'] and block_pass is not False)
    qualified = sorted([name for name, result in decisions.items() if result['qualifies']],
                       key=lambda name: (-draws[name]['macro_auroc'][0], name))
    results.update(decisions=decisions, selected=next(iter(qualified), None), training=training,
                   statistics_training=stats_receipt,
                   statistics_order_drop=difference(draws['statistics'], draws['statistics_shuffled'])['macro_auroc'],
                   contrasts={name: contrast(draws, terms) for name, terms in config['p2_contrasts'].items()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('p1', 'p2'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = (p1 if args.stage == 'p1' else p2)(args.root, config)
    payload = dict(config_sha256=digest(args.config), bootstrap_seed=config['bootstrap_seed'],
                   bootstrap_draws=config['bootstrap_draws'], results=output)
    with args.output.open('x') as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
