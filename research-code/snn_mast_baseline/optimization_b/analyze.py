"""Paired seed/ancestor bootstrap for independently calibrated frozen readouts."""

import argparse
import csv
from pathlib import Path
import time

from readout import HEADS, cutoff, load_config, read_json, require, sha, write_json
import numpy as np

ROC = ('auroc_hunyuan', 'auroc_wan', 'auroc_macro')
RATE = ('fpr', 'hunyuan', 'wan', 'macro_recall')
CONTRASTS = (('S', 'G'), ('S', 'C'), ('S', 'O'), ('G', 'O'), ('C', 'O'))


def counts(rng, n, draws):
    random = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.vstack((np.ones((1, n), dtype=np.int16), random)).astype(np.int16)


def resampled_cutoff(cal, weights, alpha):
    order = np.argsort(cal)[::-1]
    excluded = np.cumsum(weights[:, order], axis=1, dtype=np.int32) > round(len(cal) * alpha)
    require(excluded[:, -1].all(), 'Calibration bootstrap lost its denominator')
    return cal[order[np.argmax(excluded, axis=1)]]


def auc_draws(negative, positive, weights):
    length = len(negative)
    scores = np.concatenate((negative, positive))
    rank = np.argsort(scores, kind='stable')
    keys = scores[rank]
    group_starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    is_positive = rank >= length
    location = rank % length
    chunks = []
    for start in range(0, len(weights), 96):
        selected = weights[start:start + 96, location]
        neg = np.add.reduceat(selected * ~is_positive, group_starts, axis=1, dtype=np.int32)
        pos = np.add.reduceat(selected * is_positive, group_starts, axis=1, dtype=np.int32)
        twice_credit = ((2 * neg.cumsum(axis=1, dtype=np.int32) - neg) * pos).sum(axis=1)
        chunks.append(twice_credit / (2 * length**2))
    return np.concatenate(chunks)


def rates(scores, weights, cuts):
    values = np.stack([np.sum(weights * (row > cuts[:, None]), axis=1) / len(row) for row in scores], axis=1)
    return np.column_stack((values, values[:, 1:].mean(axis=1)))


def summary_stats(values, seed_weights):
    each = values[:, 0]
    point = float(each.mean())
    interval = np.quantile((seed_weights[1:].T * values[:, 1:]).sum(axis=0) / len(each), [0.025, 0.975])
    leave_one_out = (each.sum() - each) / (len(each) - 1)
    return dict(mean=point, ci95=interval.tolist(), leave_one_seed_out=[float(leave_one_out.min()), float(leave_one_out.max())],
                positive_pairs=int((each > 0).sum()))


def pack(raw, weights, names):
    return {metric: summary_stats(raw[:, :, field], weights) for field, metric in enumerate(names)}


def report_table(values, weights, arms, names):
    table = {'heads': {arm: {head: pack(values[:, ai, hi], weights, names) for hi, head in enumerate(HEADS)}
                       for ai, arm in enumerate(arms)}, 'contrasts': {}}
    for better, base in CONTRASTS:
        delta = values[:, :, HEADS.index(better)] - values[:, :, HEADS.index(base)]
        table['contrasts'][f'{better}-{base}'] = {arm: pack(delta[:, ai], weights, names) for ai, arm in enumerate(arms)}
        table['contrasts'][f'{better}-{base}']['difference_in_differences'] = pack(delta[:, 0] - delta[:, 1], weights, names)
    return table


def pair_timing(entries):
    items = [item for arm in entries for item in arm['shared'].values()]
    hits = [item for item in items if item['status'] == 'hit']
    created = [item for item in items if item['status'] == 'created']
    reuse = [item for arm in entries for item in arm['first_pair_reuse'].values()]
    return dict(created=len(created), hits=len(hits), reuse_checks=len(reuse),
                created_gpu_wait_s=sum(item['gpu_wait_seconds'] for item in created),
                created_gpu_service_s=sum(item['gpu_service_seconds'] for item in created),
                created_other_call_s=sum(item['other_call_seconds'] for item in created),
                hit_call_s=sum(item['call_seconds'] for item in hits),
                reuse_check_call_s=sum(item['call_seconds'] for item in reuse),
                verification_io_s=sum(item['verification_io_seconds'] for item in items + reuse),
                fitting_cpu_wall_s=sum(head['cpu_wall_seconds'] for arm in entries for head in arm['convergence'].values()),
                peak_gpu_bytes=max(item['details']['peak_allocated_bytes'] for item in items),
                minimum_free_bytes=min(item['free_bytes'] for item in items + reuse),
                gpu_uuids=sorted({item['details']['uuid'] for item in items}),
                arms_wall_s=sum(arm['wall_seconds'] for arm in entries))


def analyze(config, root, panel=None):
    started = time.monotonic()
    cfg = load_config(config)
    config_sha = sha(config)
    commit = (root / 'commit').read_text().strip()
    require(all(read_json(root / f'{phase}-exit.json')['exit_code'] == 0 for phase in ('first', 'rest')), 'Queue not complete')
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    seeds, arms, draws = cfg['seeds'], cfg['arms'], cfg['bootstrap_draws']
    n_dev = int(panel) if panel else cfg['ancestors']['development_test']
    n_cal = cfg['ancestors']['calibration']
    seeds_w, dev_w, cal_w = (counts(rng, length, draws) for length in (len(seeds), n_dev, n_cal))
    shape = (len(seeds), len(arms), len(HEADS), draws + 1)
    auc = np.empty((*shape, len(ROC)))
    operating = {(str(alpha), method): np.empty((*shape, len(RATE))) for alpha in cfg['alphas']
                 for method in ('frozen', 'resample_calibration')}
    rows, timing, matrix = [], {}, {}
    for si, seed in enumerate(seeds):
        entries = []
        for ai, arm in enumerate(arms):
            artifact = root / f'{seed}-{arm}.npz'
            receipt = artifact.with_suffix('.json')
            entry = read_json(receipt)
            require((entry['seed'], entry['arm'], entry['commit'], entry['config_sha256'], entry['artifact_sha256'])
                    == (seed, arm, commit, config_sha, sha(artifact)), 'Analyzed arm identity mismatch')
            entries.append(entry)
            matrix[f'{seed}/{arm}'] = dict(receipt_sha256=sha(receipt), score_sha256=entry['artifact_sha256'],
                convergence=entry['convergence'], replay=entry['replay'],
                features={split: dict(status=info['status'], sha256=info['sha256'], path=info['path'])
                          for split, info in entry['shared'].items()})
            with np.load(artifact, allow_pickle=False) as scores:
                cal, dev = scores['cal'], scores[f'dev_{panel}' if panel else 'dev']
            require(cal.shape == (len(HEADS), n_cal) and dev.shape == (len(HEADS), len(cfg['roles']), n_dev), 'Score shapes')
            for hi, head in enumerate(HEADS):
                neg, *fakes = dev[hi]
                by_gen = np.column_stack([auc_draws(neg, fake, dev_w) for fake in fakes])
                auc[si, ai, hi] = np.column_stack((by_gen, by_gen.mean(axis=1)))
                record = dict(seed=seed, arm=arm, head=head, **dict(zip(ROC, auc[si, ai, hi, 0])))
                for alpha in cfg['alphas']:
                    point = entry['points'][head][str(alpha)]
                    if panel:
                        point = point[panel]
                    frozen = rates(dev[hi], dev_w, np.repeat(point['threshold'], draws + 1))
                    require(np.allclose(frozen[0], [point[key] for key in RATE], rtol=0, atol=1e-15), 'Frozen rates differ')
                    cuts = resampled_cutoff(cal[hi], cal_w, alpha)
                    require(cuts[0] == cutoff(cal[hi], alpha) and abs(cuts[0] - point['threshold']) <= 1e-5, 'Recalibration point mismatch')
                    cuts[0] = point['threshold']
                    operating[str(alpha), 'frozen'][si, ai, hi] = frozen
                    operating[str(alpha), 'resample_calibration'][si, ai, hi] = rates(dev[hi], dev_w, cuts)
                    record.update({f'{key}_{alpha}': value for key, value in point.items()})
                rows.append(record)
        timing[str(seed)] = pair_timing(entries)
        print('analyzed', seed, flush=True)
    points = {alpha: {method: report_table(values, seeds_w, arms, RATE) for (target, method), values in operating.items()
                      if target == alpha} for alpha in map(str, cfg['alphas'])}
    o_replay = None
    if 'dev996' in cfg:
        if panel:
            from panels import reference

            target = reference(cfg)['original'][panel]
        else:
            from dev996 import CHECK

            control = CHECK / 'result.json'
            require(sha(control) == cfg['dev996']['result_sha256'], 'Control point table changed')
            metrics = read_json(control)['metrics']
            target = {arm: {key: value[label]['point'] for key, value in metrics.items() if key.endswith('_O')}
                      for arm, label in zip(arms, ('snn', 'continuous'))}
        observed = {'auc_O': auc[:, :, 0, 0, -1].mean(axis=0)}
        for alpha in map(str, cfg['alphas']):
            points_o = operating[alpha, 'frozen'][:, :, 0, 0].mean(axis=0)
            for column, name in enumerate(('fpr', 'HunyuanVideo', 'Wan2.1', 'macro')):
                observed[f'{alpha}_{name}_O'] = points_o[:, column]
        o_replay = {key: float(np.max(np.abs(value - [target[arm][key] for arm in arms])))
                    for key, value in observed.items()}
        require(max(o_replay.values()) <= 1e-12, 'DEV996 O control point mismatch')
    main = points['0.05']['resample_calibration']['contrasts']
    gate = {contrast: dict(recall=main[contrast][arms[0]]['macro_recall']['ci95'][0] > 0,
                           fpr=main[contrast][arms[0]]['fpr']['ci95'][1] <= cfg['fpr_increment_limit'])
            for contrast in ('S-G', 'S-C')}
    against_original = main['S-O'][arms[0]]
    replace = (against_original['macro_recall']['mean'] >= 0
               and against_original['fpr']['mean'] <= cfg['fpr_increment_limit'])
    suffix = f'-{panel}' if panel else ''
    write_json(root / f'results{suffix}.json', dict(commit=commit, config_sha256=config_sha, bootstrap_draws=draws,
               seed=cfg['bootstrap_seed'], denominators={**cfg['ancestors'], 'development_test': n_dev}, completion=matrix, pair_timing=timing,
               phase_exits={phase: read_json(root / f'{phase}-exit.json') for phase in ('first', 'rest')},
               screening=gate, o_control_max_abs_delta=o_replay, space_readout_pass=all(all(check.values()) for check in gate.values()),
               original_reference_pass=replace, working_points=points,
               auroc=report_table(auc, seeds_w, arms, ROC), analysis_cpu_wall_s=time.monotonic() - started))
    with (root / f'per-seed{suffix}.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('--panel', choices=('989', '993'))
    args = parser.parse_args()
    analyze(args.config, args.root, args.panel)
