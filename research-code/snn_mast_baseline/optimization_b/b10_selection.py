"""Rebuild exposure and random position ledgers without invoking the trainer."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import cos, pi

import numpy as np

from b10_stats import require


def digest(array, dtype='<i8'):
    return sha256(np.asarray(array, dtype=dtype).tobytes()).hexdigest()


def schedule(rows, cfg, recipe, seed, source):
    import torch

    def generator(*parts):
        token = '|'.join(map(str, parts)).encode()
        return torch.Generator(device='cpu').manual_seed(int.from_bytes(sha256(token).digest()[:8], 'little'))

    salt = cfg['schedule_salt']
    roles = ['real', {'H':'HunyuanVideo', 'W':'Wan2.1'}[source]]
    streams = []
    for role in roles:
        ids = sorted((index for index, row in rows.items() if row['split'] == 'train' and row['archive_role'] == role),
                     key=lambda index: rows[index]['ancestor_id'])
        require(len(ids) == 399, 'Train pool')
        rng = generator(salt, seed, role, 'order')
        order = np.concatenate([torch.randperm(399, generator=rng).numpy() for _ in range(49)])
        streams.append(np.asarray(ids)[order[:19280]])
    slots = generator(salt, seed, 'slots')
    order, table, random_ids = [], [], []
    real_offset = fake_offset = 0
    sizes = Counter()
    for step in range(1, 613):
        real_size, fake_size = 32, 32
        if step % cfg['tail_period'] == 0:
            real_size = 23 - (step // cfg['tail_period']) % 2
            fake_size = 45 - real_size
        batch = np.concatenate((streams[0][real_offset:real_offset + real_size],
                                streams[1][fake_offset:fake_offset + fake_size]))
        batch = batch[torch.randperm(len(batch), generator=slots).numpy()]
        real = np.flatnonzero([rows[int(index)]['label'] == 0 for index in batch])
        require(len(real) == real_size and len(batch) == real_size + fake_size, 'Batch labels')
        random_rng = generator('b9-tail-v1', seed, source, step)
        chosen = real[torch.randperm(real_size, generator=random_rng).numpy()[:(real_size + 19) // 20]]
        require(len(set(chosen)) == 2, 'Random selection positions')
        table.extend(chosen.tolist())
        random_ids.extend(batch[chosen].tolist())
        order.extend(batch.tolist())
        sizes[len(batch)] += 1
        real_offset += real_size
        fake_offset += fake_size
    require(sizes == {64:580, 45:32} and len(order) == 38560 and real_offset == fake_offset == 19280
            and len(table) == 1224 and len(set(order)) == 798, 'B4 budget')
    steps = cfg['steps']
    boundaries = [(tick * steps + cfg['original_updates'] - 1) // cfg['original_updates']
                  for tick in range(cfg['original_lr_period'], cfg['original_updates'], cfg['original_lr_period'])]
    rate, rates = recipe['lr'], []
    for epoch, (start, end) in enumerate(zip([0] + boundaries, boundaries + [steps])):
        if epoch:
            rate *= (1 + cos(pi * epoch / recipe['epochs'])) / (1 + cos(pi * (epoch-1) / recipe['epochs']))
        rates.extend([rate] * (end-start))
    return dict(order=digest(order), lr=digest(rates, '<f8'), random_table_sha256=digest(table),
                visits=Counter(order), random=Counter(random_ids), real=Counter(streams[0].tolist()),
                boundaries=boundaries, final_lr=rates[-1])


def expand(counts, exposures, budget=1224):
    require(all(type(key) is str and key.isdecimal() and str(int(key)) == key for key in counts),
            'Noncanonical selection index')
    require(all(type(value) is int and int(key) in exposures and 0 < value <= exposures[int(key)]
                for key, value in counts.items()), 'Invalid selection or exposure')
    require(sum(counts.values()) == budget, 'Wrong total selected')
    indices = sorted(exposures)
    return np.array([counts.get(str(index), 0) for index in indices], dtype=np.int64)


def ranked(ids, values):
    return ids[np.lexsort((ids, -values))]


def concentration(counts, exposure):
    ordered = np.sort(counts)[::-1]
    total = int(ordered.sum())
    unique = int(np.count_nonzero(counts))
    rates = counts / exposure
    return dict(selected=total, unique=unique, available=len(counts), zero=len(counts) - unique,
                coverage=unique / len(counts), median=float(np.median(counts)),
                selected_median=float(np.median(counts[counts > 0])), max_selected=int(ordered[0]),
                top1_fraction=float(ordered[0] / total), top10_fraction=float(ordered[:10].sum() / total),
                hhi=float(np.square(counts / total).sum()), max_selection_rate=float(rates.max()),
                mean_rate=float(rates.mean()), median_rate=float(np.median(rates)),
                p90_rate=float(np.quantile(rates, .9)), rate_hhi=float(np.square(rates / rates.sum()).sum()),
                exposed_48=int((exposure == 48).sum()), exposed_49=int((exposure == 49).sum()))


def metadata(ledger, motion, ids):
    real = [ledger[int(index)] for index in ids]
    streams = [entry.get('stream') or {} for entry in real]
    def numeric(field):
        result = []
        for stream in streams:
            try:
                result.append(float(Fraction(str(stream.get(field)))))
            except (ValueError, ZeroDivisionError):
                result.append(np.nan)
        return np.array(result)
    return dict(motion=np.array([motion[int(index)] for index in ids]), width=numeric('width'),
                height=numeric('height'), fps=numeric('avg_frame_rate'))


def average_ranks(values):
    _, inverse, frequency = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(frequency) - frequency / 2)[inverse]


def describe(ids, counts, exposure, logits, threshold, fields):
    rates = counts / exposure
    result = concentration(counts, exposure)
    variables = dict(**fields)
    if logits is not None:
        variables.update(logit=logits, margin=logits - threshold, above_cut=(logits > threshold).astype(float))
        result['O_top10_overlap'] = len(set(ranked(ids, counts)[:10]) & set(ranked(ids, logits)[:10]))
        if np.ptp(logits) and np.ptp(rates):
            result['rate_O_spearman'] = float(np.corrcoef(average_ranks(logits), average_ranks(rates))[0, 1])
    for name, values in variables.items():
        valid = np.isfinite(values)
        result[name + '_n'] = int(valid.sum())
        for kind, weight in [('all', np.ones(len(ids))), ('selected', counts), ('adjusted', rates)]:
            result[name + '_' + kind] = (float(np.average(values[valid], weights=weight[valid]))
                                        if weight[valid].sum() else None)
    return result


def overlaps(ids, selections):
    results = []
    for first, second in combinations(sorted(selections), 2):
        diff = [column for column, (left, right) in zip(('seed', 'source', 'arm', 'method'),
                                                        zip(first, second)) if left != right]
        if len(diff) != 1:
            continue
        left, right = selections[first], selections[second]
        row = dict(axis=diff[0], first='-'.join(map(str, first)), second='-'.join(map(str, second)),
                   frequency_overlap=float(np.minimum(left / left.sum(), right / right.sum()).sum()))
        for label, sets in [('top10', [set(ranked(ids, values)[:10]) for values in (left, right)]),
                            ('nonzero', [set(ids[values > 0]) for values in (left, right)])]:
            shared = len(sets[0] & sets[1])
            row[label + '_shared'] = shared
            row[label + '_jaccard'] = shared / len(sets[0] | sets[1])
        results.append(row)
    return results


def repeated_top(ids, selections):
    groups = sorted({key[1:] for key in selections})
    result = []
    for source, arm, method in groups:
        frequency = Counter()
        for key, counts in selections.items():
            if key[1:] == (source, arm, method):
                frequency.update(ranked(ids, counts)[:10].tolist())
        require(sum(frequency.values()) == 30, 'Top ten across three seeds')
        result.append(dict(source=source, arm=arm, method=method, distinct=len(frequency),
                           **{f'in_{num}_seeds':sum(value == num for value in frequency.values()) for num in (1,2,3)}))
    return result
