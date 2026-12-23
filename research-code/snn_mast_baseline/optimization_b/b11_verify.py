"""Independent witnesses for slot flows and FP64 loss/gradient replay; no solver or Torch imports."""

from collections import Counter
from bisect import bisect_left, bisect_right
from hashlib import sha256
import math

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_flow(batches, target, result):
    table = result['slots']
    demand = 2 * len(batches)
    check(len(table) == len(batches) and sum(target.values()) == demand, 'Flow shape')
    observed = Counter()
    for batch, positions in zip(batches, table):
        check(len(positions) <= 2 and len(set(positions)) == len(positions), 'Step or slot used twice')
        for position in positions:
            check(type(position) is int and 0 <= position < len(batch) and batch[position] in target,
                  'Flow outside original real slots')
            observed[batch[position]] += 1
    total = sum(observed.values())
    check(all(observed[row] <= target[row] for row in target), 'Flow exceeds row demand')
    check(total == result['flow'] and demand - total == result['deficit'], 'Claimed flow or deficit')
    cut = result['cut']
    if total == demand:
        check(cut is None and all(observed[row] == value for row, value in target.items())
              and all(len(pair) == 2 for pair in table), 'Full-flow row or step counts')
        return total
    check(isinstance(cut, dict), 'Missing min-cut certificate')
    rows, slots, steps = set(cut['rows']), set(map(tuple, cut['slots'])), set(cut['steps'])
    eligible = {(step, position): row for step, batch in enumerate(batches, 1)
                for position, row in enumerate(batch) if row in target}
    check(rows <= target.keys() and slots <= eligible.keys() and steps <= set(range(1, len(batches) + 1)),
          'Invalid cut membership')
    capacity = sum(value for row, value in target.items() if row not in rows)
    capacity += sum(row in rows and slot not in slots for slot, row in eligible.items())
    capacity += sum(step not in steps for step, position in slots) + 2 * len(steps)
    check(capacity == total, 'Not a maximum-flow/minimum-cut witness')
    return capacity


def check_assignment(seed, source, batches, exposure, hard, plan):
    ordered = sorted(exposure)
    check(all(type(value) is int and 0 <= value <= exposure[row] for row, value in hard.items()), 'Invalid hard counts')
    check(len(plan['receivers']) == len(plan['target']) == len(ordered), 'Mapping length')
    mapping = dict(zip(ordered, plan['receivers']))
    target = dict(zip(ordered, plan['target']))
    check(set(mapping.values()) == set(ordered) and all(type(row) is int for row in mapping.values())
          and all(type(value) is int for value in target.values()),
          'Not a permutation or non-integral target')
    fixed = {}
    for visits in (48, 49):
        donors = [row for row in ordered if exposure[row] == visits]
        keys = [(sha256(f'b11-v1|{seed}|{source}|{visits}|{row}'.encode('utf-8')).hexdigest(), row)
                for row in donors]
        for donor, (_, recipient) in zip(donors, sorted(keys)):
            check(mapping[donor] == recipient and hard[donor] == target[recipient], 'Wrong identity or target')
        check(Counter(hard[row] for row in donors) == Counter(target[row] for row in donors), 'Stratum histogram')
        fixed[str(visits)] = sum(mapping[row] == row for row in donors)
    check(Counter(row for batch in batches for row in batch if row in hard) == exposure, 'Exposure mismatch')
    check(sum(sorted(hard.values())[-10:]) == sum(sorted(target.values())[-10:]), 'Top-ten mismatch')
    check(sum(amount**2 for amount in hard.values()) == sum(amount**2 for amount in target.values()), 'HHI mismatch')
    check(check_flow(batches, hard, plan['positive']) == 2 * len(batches), 'Hard count positive control failed')
    capacity = check_flow(batches, target, plan['matched'])
    return fixed, capacity


def analytical(values, labels, method, positions=None, guard=True):
    """Raw BCE, pair and guard derivatives. Explicit signs and complete effective-batch denominators."""
    logits = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    real = np.flatnonzero(labels == 0)
    fake = np.flatnonzero(labels == 1)
    check(len(real) and len(fake) and len(real) + len(fake) == len(logits), 'Analytical labels')
    bce = np.logaddexp(0., logits * (1 - 2 * labels.astype(float))).mean()
    bce_grad = (np.exp(-np.logaddexp(0., -logits)) - labels) / len(logits)
    guard_grad = np.zeros_like(logits)
    penalty = 0.
    if guard:
        active = real[logits[real] > 0]
        penalty = (logits[active] ** 2).sum() / len(real)
        guard_grad[active] = 2 * logits[active] / len(real)
    rank_grad = np.zeros_like(logits)
    rank = 0.
    if method == 'D':
        selected = []
    elif method == 'hard':
        selected = sorted(real.tolist(), key=lambda position: (-logits[position], position))[:math.ceil(len(real)/20)]
    else:
        selected = list(positions)
    for position in selected:
        delta = logits[position] - logits[fake]
        normalizer = len(selected) * len(fake)
        rank += np.where(delta > 20, delta, np.logaddexp(0., delta)).sum() / normalizer
        pair_grad = np.where(delta > 20, 1., np.exp(-np.logaddexp(0., -delta))) / normalizer
        rank_grad[position] += pair_grad.sum()
        rank_grad[fake] -= pair_grad
    total = bce + .25 * (rank + penalty)
    return (total, bce, rank, penalty), selected, (bce_grad, rank_grad, guard_grad)


def compare(terms, gradient, reference):
    values, selected, (bce, rank, penalty) = reference
    check(terms.positions.tolist() == selected, 'Slot order disagreement')
    loss_error = float(np.max(np.abs(np.array([float(value.detach()) for value in terms[:4]]) - values)))
    grad_error = float(np.max(np.abs(gradient.detach().cpu().numpy() - bce - .25 * (rank + penalty))))
    check(max(loss_error, grad_error) <= 1e-10 and np.isfinite([loss_error, grad_error]).all(),
          f'Autograd/analytical mismatch: {loss_error}, {grad_error}')
    return loss_error, grad_error


def verify_replay(ids, logits, schedule_data, plan, result):
    """Recount by global ID, recompute signed real gradients with scalar arithmetic and original denominators."""
    real = set(ids)
    exposure = schedule_data['exposure']
    active = {row for row in ids if logits[row] > 0}
    top = set(sorted(ids, key=lambda row: (-logits[row], row))[:40])
    expected = {'hard@D', 'random'} if plan['matched']['deficit'] else {'hard@D', 'random', 'M'}
    check(set(result['tables']) == set(result['replay']) == expected, 'Missing or illegal replay method')
    checks = Counter()
    maximum = 0.

    def equal(actual, target, label):
        nonlocal maximum
        if isinstance(target, float):
            error = abs(actual - target)
            check(error <= 1e-10, f'{label}: {error}')
            maximum = max(maximum, error)
            checks['statistics'] += 1
        else:
            check(actual == target, label)
            checks['exact'] += 1

    def rank_corr(first, second):
        def midranks(data):
            ordered = sorted(data)
            return [(bisect_left(ordered, item) + bisect_right(ordered, item) - len(data))/2 for item in data]
        left, right = midranks(first), midranks(second)
        scale = math.sqrt(sum(item**2 for item in left) * sum(item**2 for item in right))
        return sum(a1 * a2 for a1, a2 in zip(left, right)) / scale if scale else None

    def normalized(amount, mass):
        return amount / mass if mass else None

    def concentration(row, key, values):
        total = math.fsum(values)
        equal(row[key + '_top10'], normalized(math.fsum(sorted(values)[-10:]), total), key + ' top10')
        equal(row[key + '_hhi'], normalized(math.fsum(item**2 for item in values), total**2), key + ' HHI')

    def distribution(record, actual):
        rates = [actual[row] / exposure[row] for row in ids]
        values = [actual[row] for row in ids]
        scores = [logits[row] for row in ids]
        equal(record['selected'], sum(values), 'Selected')
        equal(record['unique'], sum(value > 0 for value in values), 'Unique')
        equal(record['top40_unique'], sum(actual[row] > 0 for row in top), 'Top decile')
        equal(record['top40_mass'], sum(actual[row] for row in top) / 1224, 'Top mass')
        equal(record['O_selected'], math.fsum(actual[row] * logits[row] for row in ids) / 1224, 'Mean O')
        equal(record['O_rate_weighted'], math.fsum(value * score for value, score in zip(rates, scores)) /
              math.fsum(rates), 'Rate-adjusted O')
        equal(record['rho_count_O'], rank_corr(values, scores), 'Count correlation')
        equal(record['rho_rate_O'], rank_corr(rates, scores), 'Rate correlation')
        equal(record['G_selected_slots'], sum(actual[row] for row in active), 'Selected G')
        equal(record['G_unique_selected'], sum(actual[row] > 0 for row in active), 'Selected G rows')
        concentration(record, 'count', values)
        concentration(record, 'rate', rates)

    for label, field in [('hard_B9', 'hard'), ('random_B9', 'random'), ('M_target', 'target')]:
        distribution(result['history'][label], dict(zip(ids, plan[field])))
    for method, record in result['replay'].items():
        table = result['tables'][method]
        equal(len(table), 612, 'Step count')
        selected, rank_mass, guard_mass, previous = Counter(), Counter(), Counter(), {}
        gaps, bce_terms, shared = [], [], []
        steps = 0
        for index, batch in enumerate(schedule_data['batches']):
            positions = [position for position, row in enumerate(batch) if row in real]
            fake = [logits[row] for row in batch if row not in real]
            if method == 'hard@D':
                pair = sorted(positions, key=lambda position: logits[batch[position]], reverse=True)[:2]
            elif method == 'random':
                pair = schedule_data['random'][index]
            else:
                pair = plan['matched']['slots'][index]
            equal(table[index], pair, 'Slot replay')
            steps += any(batch[position] in active for position in positions)
            for position in positions:
                row = batch[position]
                score = logits[row]
                bce_terms.append(1 / (1 + math.exp(-score)) / len(batch))
                penalty = 2 * max(0., score) / len(positions)
                guard_mass[row] += penalty
                if position in pair:
                    selected[row] += 1
                    shared.append(penalty)
                    rank_mass[row] += math.fsum(1. if score - other > 20 else 1 / (1 + math.exp(other - score))
                                                for other in fake) / (2 * len(fake))
                    if row in previous:
                        gaps.append(index - previous[row])
                    previous[row] = index
        distribution(record, selected)
        guard = math.fsum(guard_mass.values())
        rank = math.fsum(rank_mass.values())
        bce = math.fsum(bce_terms)
        for label, value in [('BCE_real_l1', bce), ('G_real_l1', guard), ('rank_real_l1', rank),
                             ('G_unique', len(active)), ('G_active_slots', sum(exposure[row] for row in active)),
                             ('G_active_steps', steps), ('weighted_G_over_BCE', .25 * guard / bce),
                             ('rank_mass_on_G', normalized(math.fsum(rank_mass[row] for row in active), rank)),
                             ('G_mass_on_rank_slots', normalized(math.fsum(shared), guard)),
                             ('G_mass_on_rank_rows', normalized(math.fsum(guard_mass[row] for row in selected), guard)),
                             ('within19_fraction', sum(gap <= 19 for gap in gaps) / len(gaps)),
                             ('same_step', gaps.count(0)), ('gaps', len(gaps))]:
            equal(record[label], value, label)
        concentration(record, 'G_grad', list(guard_mass.values()))
        concentration(record, 'rank_grad', list(rank_mass.values()))
    return dict(**checks, max_absolute_error=maximum)
