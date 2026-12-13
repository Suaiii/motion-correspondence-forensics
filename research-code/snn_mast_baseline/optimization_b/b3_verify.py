"""Independently verify the first-pair acceptance and final point estimates."""

import argparse
from itertools import product
from pathlib import Path
import shutil

from b3_data import context, frozen_inputs, report
from b3_train import old_config, old_endpoint
from readout import read_json, require, sha
import numpy as np
import torch


def points(logits, cal):
    real, hunyuan, wan = logits
    result = {}
    for alpha, rank in ((.05, 21), (.01, 5)):
        cutoff = sorted(cal)[-rank]
        fpr, h, w = [float(np.count_nonzero(row > cutoff) / len(row)) for row in logits]
        for label, value in zip(('fpr', 'hunyuan', 'wan', 'macro'), (fpr, h, w, (h+w)/2), strict=True):
            result[f'{alpha}:fixed:{label}'] = value

    target = .05 * len(real)
    cutoff = sorted(real, reverse=True)[int(target)]
    above, tied = np.count_nonzero(real > cutoff), np.count_nonzero(real == cutoff)
    require(above <= target <= above + tied, '5% ROC bracket')
    weight = (target - above) / tied
    for role, scores in (('hunyuan', hunyuan), ('wan', wan)):
        result[f'matched5:{role}'] = float(((scores > cutoff).sum() + weight * (scores == cutoff).sum()) / len(scores))
        result[f'auroc:{role}'] = float(((scores[:, None] > real).sum() +
                                        .5 * (scores[:, None] == real).sum()) / (len(scores) * len(real)))
    for metric in ('matched5', 'auroc'):
        result[f'{metric}:macro'] = (result[f'{metric}:hunyuan'] + result[f'{metric}:wan']) / 2
    return result


def equal(actual, expected, label):
    require(np.allclose(actual, expected, atol=1e-12, rtol=0), f'Independent point mismatch: {label}')


def main(root, stage):
    cfg, key = context(root)
    first = read_json(root / 'first-pair.json')
    require(read_json(root / 'first.exit.json')['exit_code'] == 0 and all(first[field] == value for field, value in key.items()),
            'First-pair acceptance identity')
    _, identities, masks, cohorts = frozen_inputs(root, cfg)
    dev_indices = identities[0]['development_test']
    first_seed = cfg['seeds'][0]
    seeds = [first_seed] if stage == 'first' else cfg['seeds']
    recipe = old_config(root, cfg)
    cache = read_json(root / 'cache.json')
    replay = read_json(root / 'feature-replay.json')
    require(all(cache[field] == replay[field] == value for field, value in key.items())
            and sha(root / 'increment.pt') == cache['increment_sha256']
            and (cache['ancestors'], cache['rows']) == (85, 255)
            and set(replay['max_abs_delta']) == {'residual', 'video', 'trajectory'}
            and set(replay['max_abs_delta'].values()) == {0}, 'Feature replay acceptance')
    archive = read_json(root / 'result.json') if stage == 'final' else None
    if archive is not None:
        require(all(archive[field] == value for field, value in key.items()) and archive['cohort'] == cohorts,
                'Final evaluation identity')
    schedules, metrics, evidence = {}, {}, {}
    for seed, arm in product(seeds, cfg['arms']):
        endpoint = root / f'{seed}-{arm}'
        status_path = endpoint / 'complete.json'
        status = read_json(status_path)
        queue = read_json(root / f'train-{seed}-{arm}.exit.json')
        before, original = old_endpoint(cfg, recipe, seed, arm)
        schedule = read_json(endpoint / 'schedule.json')
        visit_counts = schedule['visits_by_row'].values()
        require(queue['exit_code'] == 0 and queue['gpu_uuid'] and queue['gpu_wait_seconds'] >= 0
                and all(status[field] == schedule[field] == value for field, value in key.items())
                and status['increment_sha256'] == cache['increment_sha256']
                and status['initial_sha256'] == original['initial_sha256']
                and status['order'] == schedule['expanded_order_sha256']
                and status['lrs'] == schedule['lr_sha256']
                and status['updates'] == cfg['updates'] and status['endpoint_replay_max_abs_delta'] == 0
                and sum(visit_counts) == status['visits'] == cfg['visits'] and len(visit_counts) == 1452
                and schedule['tails'] == cfg['tail_steps'] and sum(schedule['role_visits'].values()) == cfg['visits']
                and sha(endpoint / 'latest.pt') == status['checkpoint_sha256']
                and sha(endpoint / 'scores.npz') == status['scores_sha256'], 'Endpoint, schedule or queue acceptance')
        if seed == first_seed:
            require(sha(status_path) == first['arms'][arm] and status['checkpoint_roundtrip']
                    and status['old_replay_max_abs_delta'] <= 1e-5, 'First-pair specific replay acceptance')
        pairs = schedules.setdefault(seed, {})
        pairs[arm] = [schedule[field] for field in ('expanded_order_sha256', 'lr_sha256', 'role_visits', 'visits_by_row')]
        evidence[f'{seed}/{arm}'] = dict(receipt_sha256=sha(status_path), schedule_sha256=sha(endpoint / 'schedule.json'),
                                        old_scores_sha256=original['scores_sha256'], queue=queue, endpoint=status,
                                        role_visits=schedule['role_visits'], new_visits=schedule['new_visits'],
                                        train_clips=len(visit_counts), min_max_clip_visits=[min(visit_counts), max(visit_counts)])
        for label, directory, receipt in (('399', before, original), ('484', endpoint, status)):
            with np.load(directory / 'scores.npz', allow_pickle=False) as scores:
                require(np.array_equal(scores['dev_indices'], dev_indices), 'Development index alignment')
                calibration = scores['calibration']
                require(len(calibration) == 400 and np.isfinite(calibration).all(), 'Calibration scores')
                for alpha, rank in (('0.05', 21), ('0.01', 5)):
                    claimed = receipt['thresholds'][alpha]
                    require(sorted(calibration)[-rank] == (claimed['threshold'] if label == '399' else claimed),
                            'Strict frozen cutoff')
                for panel, mask in masks.items():
                    logits = scores['exact'][identities[1]['development_test'][:, mask]]
                    require(logits.shape == (3, int(panel)) and np.isfinite(logits).all(), 'Panel score shape')
                    actual = points(logits, calibration)
                    metrics[panel, arm, seed, label] = actual
                    if archive is not None:
                        for metric, value in actual.items():
                            expected = archive['metrics'][panel][arm][label][metric]['per_seed'][seeds.index(seed)]
                            equal(value, expected, (panel, arm, seed, label, metric))
    for arms in schedules.values():
        require(arms[cfg['arms'][0]] == arms[cfg['arms'][1]], 'Within-seed schedule equality')
    if archive is not None:
        for panel, arm in product(masks, cfg['arms']):
            for metric in metrics[panel, arm, seeds[0], '484']:
                gains = [metrics[panel, arm, seed, '484'][metric] - metrics[panel, arm, seed, '399'][metric] for seed in seeds]
                equal(gains, archive['metrics'][panel][arm]['gain'][metric]['per_seed'], (panel, arm, metric))
                equal(np.mean(gains), archive['metrics'][panel][arm]['gain'][metric]['point'], (panel, arm, metric))
        for panel in masks:
            panel_result = archive['metrics'][panel]
            for metric in metrics[panel, cfg['arms'][0], seeds[0], '484']:
                gains = [np.array(panel_result[arm]['gain'][metric]['per_seed']) for arm in cfg['arms']]
                equal(gains[0] - gains[1], panel_result['snn_minus_continuous_gain'][metric]['per_seed'], (panel, metric))
    report(root / f'{stage}-verified.json', dict(**key, stage=stage, cohorts=cohorts, endpoints=evidence,
           result_sha256=sha(root / 'result.json') if archive is not None else None,
           free_bytes=shutil.disk_usage(root).free))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('first', 'final'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args.root, args.stage)
