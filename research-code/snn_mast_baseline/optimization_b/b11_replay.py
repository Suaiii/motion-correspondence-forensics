"""Summarize cumulative supervision separately from the static B6 training-logit replay."""

from collections import Counter, defaultdict

import numpy as np
import torch

from b10_selection import average_ranks
from b11_flow import require
from b11_loss import effective, logit_vjp
from b11_verify import analytical, compare


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def concentration(mass, prefix):
    total = mass.sum()
    order = np.sort(mass)[::-1]
    return {prefix + '_top10': ratio(order[:10].sum(), total),
            prefix + '_hhi': ratio(np.dot(mass, mass), total**2)}


def distribution(ids, exposure, counts, values):
    counts = np.asarray(counts, dtype=np.int64)
    rates = counts / exposure
    total = counts.sum()
    require(total == 1224 and (counts >= 0).all() and (counts <= exposure).all(), 'Selection count domain')
    top = np.lexsort((ids, -values))[:40]
    active = values > 0
    used = counts > 0
    def spearman(mass):
        if not np.ptp(mass) or not np.ptp(values):
            return None
        return float(np.corrcoef(average_ranks(mass), average_ranks(values))[0, 1])
    return dict(selected=int(total), unique=int(used.sum()), zero=int((~used).sum()),
                median=float(np.median(counts)), maximum=int(counts.max()), top1=float(counts.max() / total),
                **concentration(counts, 'count'), **concentration(rates, 'rate'),
                O_mean=float(values.mean()), O_selected=float(np.average(values, weights=counts)),
                O_rate_weighted=float(np.average(values, weights=rates)), rho_count_O=spearman(counts),
                rho_rate_O=spearman(rates), top40_unique=int(used[top].sum()),
                top40_coverage=float(used[top].mean()), top40_mass=float(counts[top].sum() / total),
                G_unique=int(active.sum()), G_unique_selected=int((used & active).sum()),
                G_selected_slots=int(counts[active].sum()), G_share_selected=float(counts[active].sum() / total),
                G_unique_coverage=ratio((used & active).sum(), active.sum()),
                G_slot_coverage=ratio(counts[active].sum(), exposure[active].sum()))


def timing(batches, table):
    occurrences = defaultdict(list)
    for step, (batch, positions) in enumerate(zip(batches, table), 1):
        for position in positions:
            occurrences[batch[position]].append(step)
    gaps = [end - start for steps in occurrences.values() for start, end in zip(steps, steps[1:])]
    require(len(gaps) == 1224 - len(occurrences), 'Temporal gaps')
    return dict(gaps=len(gaps), same_step=gaps.count(0), gap_median=float(np.median(gaps)),
                within19_fraction=sum(gap <= 19 for gap in gaps) / len(gaps))


def replay(ids, logits, schedule_data, plan):
    batches = schedule_data['batches']
    exposure = np.array([schedule_data['exposure'][row] for row in ids])
    values = np.array([logits[row] for row in ids])
    lookup = {row: offset for offset, row in enumerate(ids)}
    full = not plan['matched']['deficit']
    history = {key: distribution(ids, exposure, plan[field], values) for key, field in
               [('hard_B9', 'hard'), ('random_B9', 'random'), ('M_target', 'target')]}
    methods = {'hard@D': None, 'random': schedule_data['random']}
    if full:
        methods['M'] = plan['matched']['slots']
    tables = {key: [] for key in methods}
    gradients = {key: np.zeros((3, len(ids))) for key in methods}
    selected_guard = Counter()
    losses = {key: np.zeros(4) for key in methods}
    maximum = np.zeros(3)
    checked = Counter()
    active_steps = 0
    for index, batch in enumerate(batches):
        raw = np.array([logits[row] for row in batch], dtype=np.float64)
        labels = np.array([int(row not in lookup) for row in batch], dtype=np.int64)
        real = np.flatnonzero(labels == 0)
        locations = [lookup[batch[position]] for position in real]
        if (raw[real] > 0).any():
            active_steps += 1
        for key, table in methods.items():
            method = 'hard' if key == 'hard@D' else key
            slots = table[index] if table is not None else None
            positions = torch.tensor(slots, dtype=torch.long) if slots is not None else None
            probe = torch.from_numpy(raw)
            target = torch.from_numpy(labels)
            terms, gradient = logit_vjp(probe, target, method, positions)
            reference = analytical(raw, labels, method, slots)
            loss_error, grad_error = compare(terms, gradient, reference)
            independent = probe.requires_grad_(True)
            components = effective(independent, target, method, positions)
            part_error = 0.
            for part, (value, expected) in enumerate(zip(components[1:4], reference[2])):
                derivative = torch.autograd.grad(value, independent)[0].numpy()
                part_error = max(part_error, float(np.max(np.abs(derivative - expected))))
                if part == 2:
                    require(not derivative[labels == 1].any(), 'G applied to fake')
                    selected_guard[key] += float(derivative[terms.positions.numpy()].sum())
                np.add.at(gradients[key][part], locations, np.abs(derivative[real]))
            require(part_error <= 1e-10, 'Raw gradient component')
            maximum = np.maximum(maximum, [loss_error, grad_error, part_error])
            tables[key].append(terms.positions.tolist())
            losses[key] += [float(value) for value in terms[:4]]
            checked.update(batches=1, logit_gradients=len(batch), component_gradients=3*len(batch), losses=4)
    replayed = {}
    for key, table in tables.items():
        counts = Counter(batch[position] for batch, positions in zip(batches, table) for position in positions)
        counts = np.array([counts[row] for row in ids])
        if key != 'hard@D':
            require(counts.tolist() == plan['target' if key == 'M' else 'random'], 'Replay ledger')
        bce, rank, guard = gradients[key]
        require(np.array_equal(bce, gradients['hard@D'][0]) and np.array_equal(guard, gradients['hard@D'][2]),
                'BCE or G depends on selection')
        real_mass = bce.sum() + .25 * (rank.sum() + guard.sum())
        details = distribution(ids, exposure, counts, values)
        details.update(timing(batches, table))
        details.update(dict(zip(('total_mean', 'BCE_mean', 'rank_mean', 'G_mean'), (losses[key]/len(batches)).tolist())))
        details.update(G_active_slots=int(exposure[values > 0].sum()), G_slot_rate=float(exposure[values > 0].sum()/19280),
                       G_active_steps=active_steps, BCE_real_l1=float(bce.sum()), G_real_l1=float(guard.sum()),
                       rank_real_l1=float(rank.sum()), G_over_BCE=ratio(guard.sum(), bce.sum()),
                       weighted_G_over_BCE=ratio(.25*guard.sum(), bce.sum()),
                       weighted_rank_over_BCE=ratio(.25*rank.sum(), bce.sum()),
                       G_part_real=ratio(.25*guard.sum(), real_mass),
                       rank_mass_on_G=ratio(rank[values > 0].sum(), rank.sum()),
                       G_mass_on_rank_slots=ratio(selected_guard[key], guard.sum()),
                       G_mass_on_rank_rows=ratio(guard[counts > 0].sum(), guard.sum()),
                       **concentration(guard, 'G_grad'), **concentration(rank, 'rank_grad'))
        replayed[key] = details
    return dict(history=history, replay=replayed, tables=tables, checks=dict(checked),
                max_errors=dict(zip(('loss', 'gradient', 'components'), maximum.tolist())))
