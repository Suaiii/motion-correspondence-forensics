"""Enforce the B4 engineering gate and evaluate the paired development matrix."""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

from analyze import auc_draws, counts, rates, resampled_cutoff
from b3_data import report
from b3_evaluate import matched
from b3_train import old_config
from b3_verify import points
from b4_protocol import DIRECTIONS, context, inputs, schedule
from b4_train import freeze_thresholds, model_dir
from readout import read_json, require, sha
import numpy as np
import torch

ROLES = ('real', 'hunyuan', 'wan')
METRIC_ROLES = {'H': 'hunyuan', 'W': 'wan'}


def endpoints(root, cfg, key, seeds, frozen, indices, layouts):
    recipe = old_config(root, cfg)
    dev = np.sort(layouts[str(cfg['sensitivity_panel'])].ravel())
    cal = indices['calibration']
    views = read_json(root / 'views.json')
    require(all(views[k] == v for k, v in key.items()) and sha(root / 'short.pt') == views['sha256']
            and views['covered'] == len(views['rows']) == 4576, 'View cache not accepted')
    lookup = {entry['row']: entry for entry in views['rows']}
    expected = set(dev) | set(cal) | set(indices['train'])
    require(set(lookup) == expected, 'View coverage mismatch')
    for i in expected:
        row, entry = frozen['rows'][i], lookup[i]
        require(entry['sample_id'] == row['sample_id'] and entry['media_sha256'] == row['expected_sha256']
                and entry['label'] == row['label'] and entry['role'] == row['archive_role']
                and entry['native_pts'] == row['dense_pts'] and entry['pixel_max'] > 0
                and entry['feature_max'] > 0 and entry['square_edge'] > cfg['short_edge'], 'View identity or dose')
    replay = read_json(root / 'chunks/0000/complete.json')
    require(replay['original_replay'] == {'residual': 0., 'video': 0., 'trajectory': 0.}, 'D feature replay')
    for arm in cfg['arms']:
        old = read_json(root / f'historical-{arm}.json')
        require(all(old[k] == v for k, v in key.items()) and old['max_abs_delta'] <= 1e-5
                and old['threshold_changes'] == 0, 'Historic prediction replay')
    receipts, scores = {}, {}
    for seed, direction in product(seeds, DIRECTIONS):
        _, _, _, plan = schedule(cfg, recipe, frozen['rows'], seed, direction)
        initial = set()
        for arm, regime in product(cfg['arms'], cfg['regimes']):
            directory = model_dir(root, seed, direction, arm, regime)
            complete = directory / 'complete.json'
            endpoint = read_json(complete)
            saved = read_json(directory / 'schedule.json')
            training = read_json(root / 'logs' / f'train-{directory.name}.json')['invocations']
            roles = {role: (cfg['visits_per_role']//2 if regime == 'M' else 0) for role in plan['visits_by_role']}
            require(all(endpoint[k] == saved[k] == v for k, v in key.items())
                    and endpoint['seed'] == seed and endpoint['direction'] == direction
                    and endpoint['arm'] == arm and endpoint['regime'] == regime
                    and endpoint['backend'] == cfg['backends'][arm] and endpoint['steps'] == cfg['steps']
                    and endpoint['visits'] == cfg['visits'] and endpoint['short_visits'] == sum(roles.values())
                    and endpoint['short_sha256'] == views['sha256']
                    and endpoint['order'] == plan['order_sha256']
                    and endpoint['lr'] == plan['lr_sha256'] and endpoint['view_order'] ==
                        (plan['views_sha256'] if regime == 'M' else 'original-only')
                    and endpoint['prediction_max_abs_delta'] == endpoint['threshold_changes'] == 0
                    and (seed != cfg['seeds'][0] or endpoint['checkpoint_roundtrip'])
                    and saved['visits_by_role'] == plan['visits_by_role'] and saved['short_by_role'] == roles
                    and saved['visits_by_row'] == {str(i): n for i, n in plan['visits_by_row'].items()}
                    and saved['short_by_row'] == ({str(i): n for i, n in plan['short_by_row'].items()} if regime == 'M' else {})
                    and training[-1]['exit_code'] == 0 and training[-1]['gpu_uuid']
                    and sha(directory / 'latest.pt') == endpoint['checkpoint_sha256']
                    and sha(directory / 'scores.npz') == endpoint['scores_sha256'], f'Model identity: {directory}')
            initial.add(endpoint['initial_sha256'])
            with np.load(directory / 'scores.npz', allow_pickle=False) as data:
                require(np.array_equal(data['dev_indices'], dev) and np.array_equal(data['cal_indices'], cal),
                        'Score row order')
                values = {name: data[name] for name in ('original', 'short320', 'calibration', 'short_calibration')}
            require(all(values[name].shape == dev.shape for name in cfg['views'])
                    and values['calibration'].shape == values['short_calibration'].shape == cal.shape
                    and all(np.isfinite(value).all() for value in values.values())
                    and freeze_thresholds(values['calibration'], cfg) == endpoint['cutoffs'], 'Scores or cutoff')
            receipts[directory.name] = dict(receipt_sha256=sha(complete), **endpoint,
                                             invocations=training)
            scores[seed, direction, arm, regime] = values
        require(len(initial) == 1, 'Initialization differs within seed and direction')
    for seed in seeds:
        require(len({item['initial_sha256'] for item in receipts.values() if item['seed'] == seed}) == 1,
                'Initialization differs across directions')
    return dev, scores, receipts


def view_metrics(logits, calibration, weights, cal_weights):
    output = {}
    for alpha, rank in ((.05, 21), (.01, 5)):
        threshold = np.sort(calibration)[-rank]
        for method, cutoff in (('fixed', np.repeat(threshold, len(weights))),
                               ('recalibrated', resampled_cutoff(calibration, cal_weights, alpha))):
            for role, samples in zip(ROLES, rates(logits, weights, cutoff).T[:3], strict=True):
                output[alpha, method, role] = samples
    hit = matched(logits, weights, .05)
    require(np.allclose(hit[:, 0], .05, atol=1e-12, rtol=0), 'Empirical matched FPR')
    for pos, role in enumerate(ROLES[1:], 1):
        output[.05, 'matched', role] = hit[:, pos]
        output[.05, 'auroc', role] = auc_draws(logits[0], logits[pos], weights)
    check = points(logits, calibration)
    for (alpha, mode, role), value in output.items():
        if mode == 'recalibrated':
            continue
        suffix = 'fpr' if role == 'real' else role
        name = f'{alpha}:fixed:{suffix}' if mode == 'fixed' else f'{"matched5" if mode == "matched" else mode}:{suffix}'
        require(abs(value[0] - check[name]) <= 1e-12, f'Independent point mismatch: {name}')
    return output


def classify_switch(original, short, cal, weights):
    output = {}
    for alpha, rank in ((.05, 21), (.01, 5)):
        cut = np.sort(cal)[-rank]
        signed = (short > cut).astype(np.int8) - (original > cut)
        signed[1:] *= -1
        for role, delta, a, b in zip(ROLES, signed, original, short, strict=True):
            output[alpha, 'new_errors', role] = weights @ (delta > 0) / len(a)
            output[alpha, 'corrections', role] = weights @ (delta < 0) / len(a)
            output[alpha, 'logit_shift', role] = weights @ (b.astype(np.float64) - a) / len(a)
            output[alpha, 'absolute_logit_shift', role] = weights @ np.abs(b.astype(np.float64) - a) / len(a)
    return output


def summarize(values, seed_weights):
    per_seed = values[:, 0]
    mean = per_seed.mean()
    draws = np.sum(seed_weights[:, 1:] * values[:, 1:], axis=0) / len(per_seed)
    return dict(point=float(mean), per_seed=per_seed.tolist(), ci95=np.quantile(draws, [.025,.975]).tolist(),
                leave_one_seed_out=((per_seed.sum()-per_seed)/(len(per_seed)-1)).tolist())


def compare_panel(cfg, layout, dev, scores, rng):
    weights = counts(rng, layout.shape[1], cfg['bootstrap_draws'])
    calibration = counts(rng, cfg['clean_calibration_real'], cfg['bootstrap_draws'])
    seed_weights = counts(rng, len(cfg['seeds']), cfg['bootstrap_draws']).T
    ix = np.searchsorted(dev, layout)
    require(np.array_equal(dev[ix], layout), 'Panel score index lookup')
    samples, switches = {}, {}
    for direction, arm, regime in product(DIRECTIONS, cfg['arms'], cfg['regimes']):
        conditions = [scores[seed, direction, arm, regime] for seed in cfg['seeds']]
        for view in cfg['views']:
            rows = [view_metrics(unit[view][ix], unit['calibration'], weights, calibration) for unit in conditions]
            samples[direction, arm, regime, view] = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        changes = [classify_switch(unit['original'][ix], unit['short320'][ix], unit['calibration'], weights)
                   for unit in conditions]
        switches[direction, arm, regime] = {key: np.stack([row[key] for row in changes]) for key in changes[0]}

    def package(values):
        return {'|'.join(map(str, key)): summarize(data, seed_weights) for key, data in values.items()}

    contrasts = {}
    for arm, regime, view in product(cfg['arms'], cfg['regimes'], cfg['views']):
        for target, source in (('H','W'), ('W','H')):
            present, absent = samples[target,arm,regime,view], samples[source,arm,regime,view]
            contrasts['migration_loss', target, arm, regime, view] = {
                key: present[key] - absent[key] for key in present if key[-1] == METRIC_ROLES[target]}
    for direction, view in product(DIRECTIONS, cfg['views']):
        for arm in cfg['arms']:
            direct, mixed = (samples[direction,arm,regime,view] for regime in cfg['regimes'])
            contrasts['M_minus_D', direction, arm, view] = {key: mixed[key] - direct[key] for key in direct}
        for regime in cfg['regimes']:
            snn, continuous = (samples[direction,arm,regime,view] for arm in cfg['arms'])
            contrasts['SNN_minus_continuous', direction, regime, view] = {key: snn[key]-continuous[key] for key in snn}
        snn, continuous = (contrasts['M_minus_D', direction, arm, view] for arm in cfg['arms'])
        contrasts['augmentation_interaction', direction, view] = {key: snn[key]-continuous[key] for key in snn}
    for arm, view in product(cfg['arms'], cfg['views']):
        for population, target_roles in (('cross', ('wan','hunyuan')), ('seen', ('hunyuan','wan'))):
            h, w = (contrasts['M_minus_D', direction, arm, view] for direction in DIRECTIONS)
            contrasts['M_minus_D', population, arm, view] = {
                (alpha, mode): (h[alpha,mode,target_roles[0]] + w[alpha,mode,target_roles[1]]) / 2
                for alpha,mode,role in h if role == target_roles[0]}
    for regime, view in product(cfg['regimes'], cfg['views']):
        h, w = (contrasts['SNN_minus_continuous', direction, regime, view] for direction in DIRECTIONS)
        contrasts['SNN_minus_continuous', 'cross', regime, view] = {
            (alpha,mode):(h[alpha,mode,'wan']+w[alpha,mode,'hunyuan'])/2
            for alpha,mode,role in h if role == 'wan'}
    for view in cfg['views']:
        snn, continuous = (contrasts['M_minus_D', 'cross', arm, view] for arm in cfg['arms'])
        contrasts['augmentation_interaction', 'cross', view] = {key:snn[key]-continuous[key] for key in snn}
    for direction, arm in product(DIRECTIONS, cfg['arms']):
        direct, mixed = (switches[direction,arm,regime] for regime in cfg['regimes'])
        contrasts['M_minus_D_flip',direction,arm] = {key:mixed[key]-direct[key] for key in direct}
    return {name: {'|'.join(condition): package(metrics) for condition, metrics in table.items()}
            for name, table in (('cells', samples), ('switches', switches), ('contrasts', contrasts))}


def decide(cfg, panels):
    primary, sensitivity = (panels[str(cfg[key])]['contrasts'] for key in ('primary_panel','sensitivity_panel'))
    screen = cfg['screen_pp']
    tail = 'i1d1|original'
    cross = primary[f'M_minus_D|cross|{tail}']
    first = cross['0.05|fixed']
    return dict(magnitude=first['point'] >= screen['min_cross_recall']/100,
                paired_lower=first['ci95'][0] > 0,
                both_directions=all(primary[f'M_minus_D|{direction}|{tail}'][f'0.05|fixed|{role}']['point'] > 0
                                    for direction, role in (('H','wan'), ('W','hunyuan'))),
                fpr_each=all(primary[f'M_minus_D|{d}|{tail}']['0.05|fixed|real']['point'] <= screen['max_fpr_rise_per_direction']/100
                             for d in DIRECTIONS),
                seen=primary[f'M_minus_D|seen|{tail}']['0.05|fixed']['point'] >= screen['min_seen_recall_change']/100,
                matched=cross['0.05|matched']['point'] >= 0,
                recalibrated=cross['0.05|recalibrated']['point'] >= 0,
                sensitivity=sensitivity[f'M_minus_D|cross|{tail}']['0.05|fixed']['point'] >= 0)


def main(root, stage):
    started = perf_counter()
    cfg, key = context(root)
    frozen, indices, layouts, panel = inputs(root, cfg)
    seeds = cfg['seeds'][:1] if stage == 'first' else cfg['seeds']
    dev, scores, receipts = endpoints(root, cfg, key, seeds, frozen, indices, layouts)
    if stage == 'first':
        require(len(receipts) == 8, 'Incomplete first block')
        service = sum(row['service_seconds'] for row in receipts.values())
        report(root / 'first-block.json', dict(**key, panel=panel, models=receipts,
                    estimated_remaining_service_seconds=service*(cfg['models']//8 - 1), verify_seconds=perf_counter()-started))
        return
    first = read_json(root / 'first-block.json')
    require(all(first[k] == v for k,v in key.items()) and first['panel'] == panel
            and all(receipts[name] == value for name,value in first['models'].items())
            and len(receipts) == cfg['models'], 'Matrix or initial block identity')
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    results = {name: compare_panel(cfg, matrix, dev, scores, rng) for name,matrix in layouts.items()}
    gate = decide(cfg, results)
    report(root / 'result.json', dict(**key, panel=panel, models=receipts, seeds=seeds,
                views_sha256=sha(root / 'views.json'), first_block_sha256=sha(root / 'first-block.json'),
                independent_points_pass=True, draws=cfg['bootstrap_draws'], results=results,
                gate=gate, pass_gate=all(gate.values()), cpu_seconds=perf_counter()-started))


if __name__ == '__main__':
    torch.set_num_threads(2)
    main(Path(sys.argv[1]), sys.argv[2])
