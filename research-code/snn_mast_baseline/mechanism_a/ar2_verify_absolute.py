"""Independently recount A-R2 absolute operating points and transition intervals."""
from time import perf_counter

import numpy as np

from ar2_data import ARMS, RUN, SOURCES, VIEWS, admitted, cells, context
from ar2_replay import sealed
from ar2_verify import estimate, feature_cut, interpolated
from audit_primary import auc_rank
from core import ROLES, read, report, require, sha


def strict_rate(scores, cuts, weights):
    cuts = np.asarray(cuts).reshape(-1, 1)
    positive = scores[None, :] > cuts
    return np.einsum('di,di->d', positive, weights) / scores.size


def transition_rates(clean, changed, cuts, weights, positive_label):
    clean_correct = (clean[None, :] > cuts[:, None]) == positive_label
    changed_correct = (changed[None, :] > cuts[:, None]) == positive_label
    categories = {
        'new_error': clean_correct & ~changed_correct,
        'corrected': ~clean_correct & changed_correct,
        'persistent_error': ~clean_correct & ~changed_correct,
        'persistent_correct': clean_correct & changed_correct,
    }
    rates = {name: np.einsum('di,di->d', flags, weights) / weights.shape[1]
             for name, flags in categories.items()}
    correct_before = rates['new_error'] + rates['persistent_correct']
    rates['clean_hits'] = correct_before
    rates['loss_given_clean_hit'] = np.divide(
        rates['new_error'], correct_before, out=np.full(len(correct_before), np.nan),
        where=correct_before > 0)
    require(np.allclose(sum(rates[name] for name in categories), 1, rtol=0, atol=1e-12),
            'Four transition classes do not partition the sample')
    return rates


def grouped_equal_fpr(scores, weights):
    real = scores[0]
    order = np.argsort(-real, kind='stable')
    ordered = real[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered) != 0) + 1]
    cut_values = ordered[starts]
    tied_mass = np.add.reduceat(weights[:, order], starts, axis=1)
    cumulative = tied_mass.cumsum(axis=1)
    target = 0.05 * len(real)
    selected = np.argmax(cumulative >= target, axis=1)
    rows = np.arange(len(weights))
    threshold = cut_values[selected]
    previous_mass = cumulative[rows, selected] - tied_mass[rows, selected]
    within_tie = (target - previous_mass) / tied_mass[rows, selected]
    results = []
    for values in scores:
        above = strict_rate(values, threshold, weights)
        at_threshold = np.einsum(
            'di,di->d', weights, values[None, :] == threshold[:, None]) / len(real)
        results.append(above + within_tie * at_threshold)
    require(np.allclose(results[0], 0.05, rtol=0, atol=1e-12),
            'Independent equal-FPR threshold')
    return np.stack(results)


def absolute_endpoint(scores, calibration, ancestor_weights, calibration_weights):
    output = {}
    for view_index, view in enumerate(VIEWS):
        current = scores[view_index]
        for role_index, role in enumerate(ROLES[1:], 1):
            output[f'auroc/{view}/{role}'] = auc_rank(
                current[0], current[role_index], np.arange(len(current[0])),
                np.arange(len(current[0])), ancestor_weights)

        matched = grouped_equal_fpr(current, ancestor_weights)
        for role_index, role in enumerate(ROLES):
            output[f'equal5/{view}/{role}'] = matched[role_index]

        if view_index == 0:
            for alpha, rank in (('0.05', 21), ('0.01', 5)):
                fixed = np.repeat(np.sort(calibration)[-rank], len(ancestor_weights))
                recalibrated = feature_cut(calibration, calibration_weights, rank)
                for mode, cutoffs in ((f'fixed{alpha}', fixed),
                                      (f'recal{alpha}', recalibrated)):
                    for role_index, role in enumerate(ROLES):
                        output[f'{mode}/{view}/{role}'] = strict_rate(
                            current[role_index], cutoffs, ancestor_weights)
            continue

        for alpha, rank in (('0.05', 21), ('0.01', 5)):
            fixed = np.repeat(np.sort(calibration)[-rank], len(ancestor_weights))
            recalibrated = feature_cut(calibration, calibration_weights, rank)
            for mode, cutoffs in ((f'fixed{alpha}', fixed),
                                  (f'recal{alpha}', recalibrated)):
                rates = []
                for role_index, role in enumerate(ROLES):
                    rate = strict_rate(current[role_index], cutoffs, ancestor_weights)
                    rates.append(rate)
                    output[f'{mode}/{view}/{role}'] = rate
                    transitions = transition_rates(
                        scores[0, role_index], current[role_index], cutoffs,
                        ancestor_weights, role_index > 0)
                    for name, value in transitions.items():
                        output[f'{mode}/{view}/{role}/{name}'] = value

    return output


def verify():
    started = perf_counter()
    _, contract, key = context()
    manifest = admitted(key)
    reference = read(RUN / 'results.json')
    require(all(reference[name] == key[name] for name in key)
            and reference['inputs_sha256'] == sha(RUN / 'inputs.json'),
            'Primary A-R2 result identity')
    archived = {cell: sealed(cell, key, manifest)[:2] for cell in cells(contract)}
    seeds = contract['seeds']
    draws = contract['bootstrap_draws']
    rng = np.random.default_rng(contract['AR2']['bootstrap_seed'])
    panels = {}

    for size in ('989', '993'):
        layout = np.asarray(manifest['layout'][size], dtype=np.int64)
        count = int(size)
        require(layout.shape == (3, count), f'Panel shape {size}')
        ancestors = np.vstack((
            np.ones(count, dtype=np.int64),
            rng.multinomial(count, np.full(count, 1/count), size=draws)))
        calibration_weights = np.vstack((
            np.ones(400, dtype=np.int64),
            rng.multinomial(400, np.full(400, 1/400), size=draws)))
        seed_weights = np.vstack((
            np.ones((1, len(seeds)), dtype=np.int64),
            rng.multinomial(
                len(seeds), np.full(len(seeds), 1/len(seeds)), size=draws)))[1:]
        observations = {}

        for seed in seeds:
            for source in SOURCES:
                for arm in ARMS:
                    scores, calibration = archived[seed, source, arm]
                    metrics = absolute_endpoint(
                        scores[:, layout], calibration, ancestors, calibration_weights)
                    for name, values in metrics.items():
                        observations.setdefault(f'{source}/{arm}/{name}', []).append(values)

        differences = []
        for name, seed_values in observations.items():
            measured = estimate(np.stack(seed_values), seed_weights)
            expected = reference['panels'][size]['absolute'][name]
            for statistic, values in measured.items():
                difference = np.abs(np.asarray(values) - np.asarray(expected[statistic]))
                differences.append(float(np.max(difference)))

        require(set(observations) == set(reference['panels'][size]['absolute']),
                f'Independent absolute metric coverage on panel {size}')
        maximum = max(differences)
        require(maximum < 1e-12,
                f'Independent absolute count or interval discrepancy on {size}: {maximum}')
        panels[size] = dict(metrics=len(observations), maximum_difference=maximum)

    report(RUN / 'independent-absolute.json', dict(
        **key, results_sha256=sha(RUN / 'results.json'), panels=panels,
        cpu_seconds=perf_counter() - started))


if __name__ == '__main__':
    verify()
