"""Shared ancestor, seed-block and calibration draws for frozen B5 predictions."""

from collections import defaultdict
from itertools import product
import hashlib

from analyze import counts, resampled_cutoff
from b3_evaluate import matched
from b5_data import ROLES
from readout import require
import numpy as np

TARGETS = ('H', 'W')
ARMS = ('i1d1', 'i1d0')
STRATA = ('low', 'mid', 'high', 'missing')


def weights(cfg, panel):
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    for name in ('989', '993'):
        n, m = int(name), len(cfg['seeds'])
        last = [counts(rng, size, cfg['bootstrap_draws']) for size in (n, cfg['calibration'], m)]
        if name == panel:
            break
    dev, cal, seeds = last
    omit = 1 - np.eye(m, dtype=np.int16)
    one = np.eye(m, dtype=np.int16)
    return (np.concatenate((np.repeat(dev[:1], 2*m + 1, axis=0), dev[1:])),
            np.concatenate((np.repeat(cal[:1], 2*m + 1, axis=0), cal[1:])),
            np.concatenate((seeds[:1], omit, one, seeds[1:])))


def ratio(a, b):
    return np.divide(np.asarray(a, dtype=float), b, out=np.full(np.shape(a), np.nan), where=b != 0)


def nullable(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def summaries(series, m):
    output = {}
    for key, value in series.items():
        value = np.concatenate(value)
        samples = value[2*m+1:]
        finite = samples[np.isfinite(samples)]
        output[key] = dict(point=nullable(value[:1])[0], ci95=np.quantile(finite, [.025, .975]).tolist()
                           if len(finite) else [None, None], valid_draws=len(finite),
                           loo=nullable(value[1:m+1]), per_seed=nullable(value[m+1:2*m+1]))
    return output


def groups(input_record, name):
    axes = np.asarray(input_record['layouts'][name])
    values = {}
    for metric, row_values in input_record['strata'].items():
        for role, axis in zip(input_record['layout_roles'], axes, strict=True):
            limits = input_record['cuts'][metric][role]['cut']
            raw = np.asarray([row_values[str(i)] for i in axis], dtype=float)
            valid = np.isfinite(raw)
            level = np.where(valid, np.searchsorted(limits, raw, side='right'), 3)
            values[role, metric] = {name: level == j for j, name in enumerate(STRATA)}
    return values


class DrawBlock:
    def __init__(self, dev, seed):
        self.dev = dev.astype(np.float32)
        self.seed = seed.T.astype(np.float32)
        self.seed_total = self.seed.sum(axis=0)
        self.n = dev.shape[1]

    def mean(self, hits, mask=None):
        weight = self.dev if mask is None else self.dev * mask
        per_seed = np.einsum('sbn,bn->sb', hits, weight, dtype=np.float64)
        return ratio((self.seed * per_seed).sum(axis=0), self.seed_total * weight.sum(axis=1))

    def static_mean(self, values):
        per_seed = values @ self.dev.T
        return (self.seed * per_seed).sum(axis=0) / (self.seed_total*self.n)

    def joint(self, left, right):
        return {'both': self.mean(left & right), 'first_only': self.mean(left & ~right),
                'second_only': self.mean(~left & right), 'neither': self.mean(~left & ~right)}

    def distinct(self, left, right):
        seed = self.seed[..., None]
        left_mass = (seed * left).sum(axis=0)
        right_mass = (seed * right).sum(axis=0)
        diag = (seed**2 * (left & right)).sum(axis=0)
        remaining = seed * (self.seed_total[None, :, None] - seed)
        mass = self.seed_total**2 - (self.seed**2).sum(axis=0)
        joint = ratio(np.sum(self.dev * (left_mass * right_mass - diag), axis=1), mass*self.n)
        first = ratio(np.sum(self.dev * (remaining * left).sum(axis=0), axis=1), mass*self.n)
        second = ratio(np.sum(self.dev * (remaining * right).sum(axis=0), axis=1), mass*self.n)
        return dict(both=joint, first_only=first-joint, second_only=second-joint, neither=1-first-second+joint)


def overlap(raw):
    both = raw['both']
    first = both + raw['first_only']
    second = both + raw['second_only']
    union = first + raw['second_only']
    return dict(**raw, first=first, second=second, second_given_first=ratio(both, first),
                first_given_second=ratio(both, second), jaccard=ratio(both, union), excess=both-first*second)


def add(target, name, entries):
    target.update({f'{name}/{suffix}': value for suffix, value in entries.items()})


def tasks(hits, block, strata, minimum):
    result = {}
    for target, role in enumerate(TARGETS):
        seen, held = hits[:, target, :, :, target+1], hits[:, 1-target, :, :, target+1]
        losses = seen & ~held
        for a, arm in enumerate(ARMS):
            migration = block.joint(seen[a], held[a])
            add(result, f'{role}/{arm}/migration', dict(**migration, net=migration['first_only']-migration['second_only'],
                seen=migration['both']+migration['first_only'], held=migration['both']+migration['second_only']))
            true_seen, true_held = hits[a, target, :, :, 0], hits[a, 1-target, :, :, 0]
            false = block.joint(true_seen, true_held)
            add(result, f'{role}/{arm}/real', dict(**false, net=false['second_only']-false['first_only'],
                seen=false['both']+false['first_only'], held=false['both']+false['second_only']))
            for role_name, left, right in ((ROLES[target+1], seen[a], held[a]), (ROLES[0], true_seen, true_held)):
                for metric in ('motion', 'bitrate'):
                    for level, mask in strata[role_name, metric].items():
                        if mask.sum() < minimum:
                            continue
                        loss, repair = left & ~right, ~left & right
                        x, y = block.mean(loss, mask), block.mean(repair, mask)
                        add(result, f'{role}/{arm}/strata/{role_name}/{metric}/{level}',
                            dict(first_only=x, second_only=y, net=x-y,
                                 contribution=block.mean((loss.astype(np.int8)-repair) * mask)))
        first, second = losses
        add(result, f'{role}/loss_overlap/paired', overlap(block.joint(first, second)))
        add(result, f'{role}/loss_overlap/snn_other_seed', overlap(block.distinct(first, first)))
        add(result, f'{role}/loss_overlap/continuous_other_seed', overlap(block.distinct(first, second)))
        pair = block.joint(held[0], held[1])
        add(result, f'{role}/cross_arm', dict(**pair, net=pair['first_only']-pair['second_only']))
        pair = block.joint(hits[0, 1-target, :, :, 0], hits[1, 1-target, :, :, 0])
        add(result, f'{role}/real_arm', dict(**pair, net=pair['first_only']-pair['second_only']))
    return result


def cuts(cal, cal_weights, alpha, rank, re):
    return np.stack([resampled_cutoff(row, cal_weights, alpha) if re else
                     np.full(len(cal_weights), np.sort(row)[-rank], dtype=cal.dtype)
                     for row in cal.reshape(-1, cal.shape[-1])]).reshape(*cal.shape[:3], -1)


def hit_block(scores, cutoff, start, end):
    return scores[..., None, :, :] > cutoff[..., start:end, None, None]


def matched_rates(logits, w):
    results = []
    for i in range(len(logits)):
        values = [matched(logits[i], block, .05) for block in np.array_split(w, max(1, len(w)//128))]
        results.append(np.concatenate(values).T)
    return np.stack(results)


def matched_margins(scores, dev, seed):
    rates = {(a, d): matched_rates(scores[a, d], dev) for a, d in product(range(2), repeat=2)}
    weight = seed.T / seed.sum(axis=1)
    out = {}
    for t, target in enumerate(TARGETS):
        held_rates = []
        for a, arm in enumerate(ARMS):
            seen = (rates[a,t][:, t+1] * weight).sum(axis=0)
            held = (rates[a,1-t][:, t+1] * weight).sum(axis=0)
            add(out, f'{target}/{arm}/matched5', dict(seen=seen, held=held, net=seen-held))
            held_rates.append(held)
        out[f'{target}/cross_arm/matched5_net'] = held_rates[0]-held_rates[1]
    return out


def case_index(cfg, source, position, logits, cal):
    out = {}
    original = logits > np.sort(cal, axis=-1)[..., -21, None, None]
    for t, target in enumerate(TARGETS):
        seen, held = original[:, t, :, t+1], original[:, 1-t, :, t+1]
        loss = seen & ~held
        ids = np.asarray(source['dev'])[position[t+1]]
        out[target] = {}
        for label, event in (('shared_loss', loss[0] & loss[1]),
                             ('snn_only_hit', held[0] & ~held[1]), ('continuous_only_hit', ~held[0] & held[1])):
            frequencies = event.sum(axis=0)
            candidates = []
            for j, row in enumerate(ids):
                sample = source['samples'][str(row)]
                tie = hashlib.sha256(f"{cfg['case_salt']}|{target}|{label}|{sample}".encode()).hexdigest()
                candidates.append((-int(frequencies[j]), tie, int(row), j))
            chosen = []
            for negative, tie, row, j in sorted(candidates)[:cfg['cases_per_event']]:
                if negative == 0:
                    continue
                margins = logits[:, :, :, t+1, j] - np.sort(cal, axis=-1)[..., -21]
                take = event[:, j]
                chosen.append(dict(case=tie[:16], global_row=row, sample=source['samples'][str(row)],
                    ancestor=source['ancestors'][str(row)], frequency=-negative,
                    seeds=[s for s, selected in zip(cfg['seeds'], take, strict=True) if selected],
                    median_signed_margin=np.median(margins[:, :, take], axis=-1).tolist(),
                    minimum_absolute_margin=np.min(np.abs(margins[:, :, take]), axis=-1).tolist()))
            out[target][label] = chosen
    return out


def cpu_panel(cfg, source, panel, scores, cal, scenario, result, case_output):
    dev_weights, cal_weights, seed_weights = weights(cfg, panel)
    strata = groups(source, panel)
    thresholds = cfg['strict_greater_ranks']
    result['stratum_counts'] = {'/'.join((role, metric, level)): int(mask.sum())
                               for (role, metric), levels in strata.items() for level, mask in levels.items()}
    m = len(cfg['seeds'])
    for alpha, rank in thresholds.items():
        for re in (False, True):
            cutoff = cuts(cal, cal_weights, float(alpha), rank, re)
            metrics = defaultdict(list)
            if not re:
                decisions = hit_block(scores, cutoff, 0, 1)[:,:,:,0]
                tiny = {}
                for a,arm in enumerate(ARMS):
                    for t,target in enumerate(TARGETS):
                        for j in (0,t+1):
                            left, right = decisions[a,t,:,j], decisions[a,1-t,:,j]
                            role = ROLES[j]
                            for metric in ('motion','bitrate'):
                                for level, mask in strata[role,metric].items():
                                    if mask.sum() >= cfg['min_stratum_ancestors']:
                                        continue
                                    prefix = f'{target}/{arm}/{role}/{metric}/{level}'
                                    tiny[prefix+'/first_only'] = int(np.count_nonzero((left & ~right)[:,mask]))
                                    tiny[prefix+'/second_only'] = int(np.count_nonzero((~left & right)[:,mask]))
                result[f'{scenario}/{alpha}/small_stratum_counts'] = tiny
            for start in range(0, len(dev_weights), 64):
                end = start+64
                block = DrawBlock(dev_weights[start:end], seed_weights[start:end])
                raw = tasks(hit_block(scores, cutoff, start, end), block, strata, cfg['min_stratum_ancestors'])
                for name, value in raw.items():
                    metrics[name].append(value)
            result[f'{scenario}/{alpha}/{"recalibrated" if re else "fixed"}'] = summaries(metrics, m)
    result[f'{scenario}/matched'] = summaries({k: [v] for k, v in
        matched_margins(scores, dev_weights, seed_weights).items()}, m)
    if panel == '989' and scenario == 'D/original':
        case_output.update(case_index(cfg, source, panel_positions(source, panel), scores, cal))


def panel_positions(source, panel):
    order = [source['layout_roles'].index(role) for role in ROLES]
    layout = np.asarray(source['layouts'][panel])[order]
    position = np.searchsorted(source['dev'], layout)
    require(np.array_equal(np.asarray(source['dev'])[position], layout), 'Explicit analysis row mapping')
    return position
