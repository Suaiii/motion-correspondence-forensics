"""Compare three frozen reference seeds to their fixed-budget extensions."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import sys
from time import perf_counter

from analyze import auc_draws, counts, rates, resampled_cutoff
from b3_bitrate import QUALIFICATION_SHA, original_indices
from b3_data import QUALIFICATION, context, frozen_inputs, report
from b3_train import old_config, old_endpoint
from readout import read_json, require, sha
import numpy as np
import torch


def matched(logits, weights, target):
    neg = logits[0]
    ordered = np.argsort(-neg, kind='stable')
    distinct, starts = np.unique(-neg[ordered], return_index=True)
    mass = np.add.reduceat(weights[:, ordered], starts, axis=1, dtype=np.int32)
    cumul = mass.cumsum(axis=1)
    required = target * len(neg)
    chosen = np.argmax(cumul >= required, axis=1)
    take = np.arange(len(weights)), chosen
    fraction = 1 - (cumul[take] - required) / mass[take]
    cut = -distinct[chosen]
    return np.column_stack([((weights * (scores > cut[:, None])).sum(axis=1)
                + fraction * (weights * (scores == cut[:, None])).sum(axis=1)) / len(neg) for scores in logits])


def metric_table(logits, cal, weights, cal_weights):
    facts = {}
    for alpha in (.05, .01):
        threshold = np.sort(cal)[-round(len(cal) * alpha)-1]
        for mode, cuts in (('fixed', np.repeat(threshold, len(weights))),
                           ('recalibrated', resampled_cutoff(cal, cal_weights, alpha))):
            for name, values in zip(('fpr', 'hunyuan', 'wan', 'macro'), rates(logits, weights, cuts).T, strict=True):
                facts[f'{alpha}:{mode}:{name}'] = values
    scores = matched(logits, weights, .05)
    require(np.allclose(scores[:, 0], .05, rtol=0, atol=1e-12), 'Equal FPR diagnostic failed')
    facts['matched5:macro'] = scores[:, 1:].mean(axis=1)
    for column, role in enumerate(('hunyuan', 'wan'), 1):
        facts[f'matched5:{role}'] = scores[:, column]
        facts[f'auroc:{role}'] = auc_draws(logits[0], logits[column], weights)
    facts['auroc:macro'] = (facts['auroc:hunyuan'] + facts['auroc:wan']) / 2
    return facts


def interval(samples):
    samples = np.stack(samples)
    estimate = samples.mean(axis=0)
    return dict(point=float(estimate[0]), ci95=np.quantile(estimate[1:], [.025, .975]).tolist(),
                per_seed=samples[:, 0].tolist())


def summarize(rows):
    return {metric: interval([item[metric] for item in rows]) for metric in rows[0]}


def difference(left, right):
    return [{metric: later[metric] - before[metric] for metric in later}
            for later, before in zip(left, right, strict=True)]


def format_key(meta):
    stream = meta['stream']
    fps = stream.get('avg_frame_rate')
    fps = str(Fraction(fps)) if fps and fps != '0/0' else 'unknown'
    return tuple(str(stream.get(name, 'unknown')) for name in ('width', 'height')) + (fps, stream.get('codec_name', 'unknown'))


def origin(meta):
    return str(meta.get('real_source') or meta.get('generator') or 'unknown')


def quantiles(values):
    valid = [value for value in values if value is not None]
    return dict(n=len(valid), missing=len(values) - len(valid), q10_q50_q90=np.quantile(valid, [.1, .5, .9]).tolist() if valid else None)


def bias_audit(cfg, frozen, inc, ledger, layouts, predictions):
    base = [(row, float(frozen['trajectory'][index, 0])) for index, row in enumerate(frozen['rows']) if row['split'] == 'train']
    extra = [(row, float(inc['trajectory'][index, 0])) for index, row in enumerate(inc['rows'])]
    panels = {name: [(frozen['rows'][i], float(frozen['trajectory'][i, 0])) for i in layout.ravel()] for name, layout in layouts.items()}
    roles = cfg['roles']
    motion_cuts = {role: np.quantile([value for row, value in base if row['archive_role'] == role], [1/3, 2/3]) for role in roles}
    collections = {'old399': base, 'increment85': extra, **panels}

    def tags(row, value):
        meta = ledger[row['sample_id']]
        geometry = format_key(meta)
        return geometry, int(np.searchsorted(motion_cuts[row['archive_role']], value, side='right'))

    groups = {}
    for group, clips in collections.items():
        groups[group] = {}
        for role in roles:
            selected = [(r, v) for r, v in clips if r['archive_role'] == role]
            fmts, layers = zip(*(tags(r, v) for r, v in selected))
            groups[group][role] = dict(n=len(selected), formats=Counter('x'.join(fmt) for fmt in fmts),
                pixel_format=Counter(ledger[row['sample_id']]['stream'].get('pix_fmt', 'unknown') for row, _ in selected),
                origins=Counter(origin(ledger[row['sample_id']]) for row, _ in selected),
                motion=quantiles([value for _, value in selected]), motion_layers=Counter(layers),
                bitrate_bps=quantiles([ledger[row['sample_id']].get('bit_rate') for row, _ in selected]),
                joint_types=Counter('/'.join((*fmt, str(layer))) for fmt, layer in zip(fmts, layers, strict=True)))
    common = {}
    for name, table in groups.items():
        sets = [set(table[role]['formats']) for role in roles]
        all_roles = set.intersection(*sets)
        common[name] = dict(all_roles_format_cells=len(all_roles), matched_role_rows={role: sum(table[role]['formats'][fmt] for fmt in all_roles) for role in roles},
                            format_intersections_real_to_generator={role: len(sets[0] & sets[i]) for i, role in enumerate(roles) if i})
        if name in layouts:
            for field in ('formats', 'joint_types'):
                common[name][f'development_on_training_{field}'] = {
                    role: {pool: sum(count for label, count in table[role][field].items() if label in groups[pool][role][field])
                           for pool in ('old399', 'increment85')} for role in roles}
            for group_fields in ('formats', 'joint_types'):
                common[name][f'development_on_union_{group_fields}'] = {
                    role: sum(count for label, count in table[role][group_fields].items()
                              if any(label in groups[pool][role][group_fields] for pool in ('old399', 'increment85'))) for role in roles}

    strata = {}
    for panel, clips in panels.items():
        strata[panel] = {}
        for role_index, role in enumerate(roles):
            role_rows = [(row, val) for row, val in clips if row['archive_role'] == role]
            format_keys = ['x'.join(tags(row, val)[0]) for row, val in role_rows]
            layers = [tags(row, val)[1] for row, val in role_rows]
            levels = {f'motion:{index}': np.array(layers) == index for index in range(3)}
            levels.update({f'format:{value}': np.array(format_keys) == value for value in sorted(set(format_keys))})
            sources = [origin(ledger[row['sample_id']]) for row, _ in role_rows]
            levels.update({f'source:{value}': np.array(sources) == value for value in sorted(set(sources))
                           if len(set(sources)) > 1})
            strata[panel][role] = {}
            for label, mask in levels.items():
                entry = dict(n=int(mask.sum()))
                if entry['n'] >= cfg['minimum_stratum']:
                    entries = predictions[panel]
                    entry['delta_fixed_5pct'] = {}
                    for arm in cfg['arms']:
                        deltas = []
                        for old, new in entries[arm]:
                            changes = [(dev[role_index, mask] > np.sort(cal)[-21]).mean() for dev, cal in (old, new)]
                            deltas.append(float(changes[1] - changes[0]))
                        entry['delta_fixed_5pct'][arm] = dict(point=float(np.mean(deltas)), per_seed=deltas)
                strata[panel][role][label] = entry
    return dict(groups=groups, common_support=common, strata=strata,
                source_distinguishable={panel: {role: len(groups[panel][role]['origins']) > 1 for role in roles}
                                        for panel in panels},
                motion_tertile_cut={role: values.tolist() for role, values in motion_cuts.items()},
                minimum_stratum=cfg['minimum_stratum'])


def main(root):
    start = perf_counter()
    cfg, key = context(root)
    require(read_json(root / 'rest.exit.json')['exit_code'] == 0, 'Training queue is incomplete')
    frozen, identities, masks, panel_evidence = frozen_inputs(root, cfg)
    cache = read_json(root / 'cache.json')
    require(sha(root / 'increment.pt') == cache['increment_sha256'], 'Increment artifact identity')
    inc = torch.load(root / 'increment.pt', weights_only=True, map_location='cpu', mmap=True)
    require(len(inc['rows']) == 255, 'Missing increment')
    cal, dev = (identities[0][split] for split in ('calibration', 'development_test'))
    layout = {panel: dev[identities[1]['development_test'][:, mask]] for panel, mask in masks.items()}
    comparison, predictions, ids = {}, {}, {}
    train_recipe = old_config(root, cfg)
    for panel, mask in masks.items():
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        weights = counts(rng, int(panel), cfg['bootstrap_draws'])
        cal_weights = counts(rng, len(cal), cfg['bootstrap_draws'])
        results, predictions[panel], deltas = {}, {}, {}
        for arm in cfg['arms']:
            raw = {'399': [], '484': []}
            predictions[panel][arm] = []
            for seed in cfg['seeds']:
                old, original = old_endpoint(cfg, train_recipe, seed, arm)
                new = root / f'{seed}-{arm}'
                endpoint = read_json(new / 'complete.json')
                require(all(endpoint[field] == value for field, value in key.items()) and endpoint['visits'] == cfg['visits']
                        and endpoint['updates'] == cfg['updates'] and endpoint['seed'] == seed and endpoint['arm'] == arm
                        and endpoint['increment_sha256'] == cache['increment_sha256'] and endpoint['backend'] == cfg['backends'][arm]
                        and endpoint['initial_sha256'] == original['initial_sha256']
                        and endpoint['endpoint_replay_max_abs_delta'] == 0
                        and sha(new / 'latest.pt') == endpoint['checkpoint_sha256'] and sha(new / 'scores.npz') == endpoint['scores_sha256'], 'New endpoint identity')
                if seed == cfg['seeds'][0]:
                    require(endpoint['checkpoint_roundtrip'] and endpoint['old_replay_max_abs_delta'] <= 1e-5,
                            'First-pair checkpoint or control replay')
                ids[f'{seed}/{arm}'] = dict(old_scores_sha256=original['scores_sha256'], new_receipt_sha256=sha(new / 'complete.json'), **endpoint)
                pair = []
                for status, source, receipt in (('399', old, original), ('484', new, endpoint)):
                    with np.load(source / 'scores.npz', allow_pickle=False) as scores:
                        require(np.array_equal(scores['dev_indices'], dev), 'Development row order changed')
                        logits, calibration = scores['exact'][identities[1]['development_test'][:, mask]], scores['calibration']
                    require(len(calibration) == len(cal) == 400 and np.isfinite(logits).all()
                            and np.isfinite(calibration).all(), 'Nonfinite or misaligned scores')
                    for alpha, rank in (('0.05', 21), ('0.01', 5)):
                        archived = receipt['thresholds'][alpha]
                        expected = archived['threshold'] if status == '399' else archived
                        require(np.sort(calibration)[-rank] == expected, 'Frozen cutoff mismatch')
                    raw[status].append(metric_table(logits, calibration, weights, cal_weights))
                    pair.append((logits, calibration))
                predictions[panel][arm].append(pair)
            deltas[arm] = difference(raw['484'], raw['399'])
            results[arm] = {**{group: summarize(table) for group, table in raw.items()}, 'gain': summarize(deltas[arm])}
        results['snn_minus_continuous_gain'] = summarize(difference(deltas['i1d1'], deltas['i1d0']))
        comparison[panel] = results
    gain = comparison['989']['i1d1']['gain']
    sensitivity = comparison['993']['i1d1']['gain']
    recall = '0.05:fixed:macro'
    gate = dict(recall=gain[recall]['point'] >= cfg['recall_gain_min'],
                fpr=gain['0.05:fixed:fpr']['point'] <= cfg['fpr_increment_max'],
                seed_direction=sum(value > 0 for value in gain[recall]['per_seed']) >= cfg['minimum_positive_pairs'],
                matched_fpr=gain['matched5:macro']['point'] > 0,
                sensitivity=sensitivity[recall]['point'] >= 0 and sensitivity['matched5:macro']['point'] >= 0)
    require(sha(QUALIFICATION) == QUALIFICATION_SHA, 'Frozen qualification identity')
    with QUALIFICATION.open() as source:
        ledger = {row['sample_id']: row for row in map(json.loads, source) if row['eligible']}
    ledger.update({row['sample_id']: row for row in inc['rows']})
    bitrate_path = root / 'original-bitrate.json'
    bitrates = read_json(bitrate_path)
    expected = {frozen['rows'][index]['sample_id']
                for indices in original_indices(frozen, identities, masks).values() for index in indices}
    require(all(bitrates[field] == value for field, value in key.items()) and bitrates['panels'] == panel_evidence
            and bitrates['qualification_sha256'] == QUALIFICATION_SHA and set(bitrates['values']) == expected
            and {sample for sample, value in bitrates['values'].items() if value is None} == set(bitrates['unavailable']),
            'Original bitrate receipt identity')
    for sample, value in bitrates['values'].items():
        ledger[sample]['bit_rate'] = value
    bias = bias_audit(cfg, frozen, inc, ledger, layout, predictions)
    report(root / 'result.json', dict(**key, cohort=panel_evidence, seeds=cfg['seeds'], bootstrap_draws=cfg['bootstrap_draws'],
               engineering=ids, metrics=comparison, gate=gate, pass_gate=all(gate.values()), bias=bias,
               original_bitrate_sha256=sha(bitrate_path), wall_seconds=perf_counter() - start))


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(Path(sys.argv[1]))
