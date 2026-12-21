"""Bind B9 to audited B4 inputs, schedules and software versions."""

import json
from pathlib import Path
import shutil

import numpy as np
import torch

from b3_data import DOCS, tensor_sha
from b3_train import old_config
from b4_protocol import context as b4_context, inputs, schedule
from readout import CACHE, HELPER, read_json, require, sha


def setup(root):
    config = root / DOCS / 'B9_CONFIG.json'
    settings = read_json(config)
    require(root.resolve() == Path(settings['run']).resolve(), 'Wrong B9 private run')
    if shutil.disk_usage(root).free < sum(settings[field] for field in
            ('minimum_free_bytes', 'a_reserve_bytes', 'b_allowance_bytes')):
        raise RuntimeError('B9 needs disk expansion. Stop and notify the user.')
    archive = root / settings['round_directory']
    contract = read_json(archive/'ROUND.json')
    refs = read_json(archive/'B4_D_REFERENCE.json')
    prior = read_json(archive.parent/'ROUND_TRANSFER_20261215.json')['read_only']
    require(sha(archive/'B4_D_REFERENCE.json') == contract['reference_sha256']
            and sha(HELPER) == prior['helper_sha256'] and Path(prior['dense']) == CACHE, 'Reference or GPU helper')
    identity = dict(commit=(root/'commit').read_text().strip(), config_sha256=sha(config))
    return settings, contract, refs, prior, identity


def dataset(prior):
    old = Path(prior['input_run'])
    cfg, _ = b4_context(old)
    require(sha(old/DOCS/'B4_CONFIG.json') == prior['b4_config_sha256'] and
            cfg['cache_sha256'] == prior['dense_sha256'], 'B4 config/cache')
    frozen, indices, layouts, panels = inputs(old, cfg)
    require(panels == prior['source_index'], 'Panel identities')
    cal = np.asarray(indices['calibration'])
    dev = np.sort(layouts['993'].ravel())
    return cfg, old_config(old, cfg), frozen, indices, layouts, cal, dev


def original_scores(path, cal, dev):
    with np.load(path, allow_pickle=False) as scores:
        require(np.array_equal(scores['dev_indices'], dev) and np.array_equal(scores['cal_indices'], cal),
                f'Score axes: {path}')
        values = tuple(scores[key] for key in ('calibration', 'original'))
    require(all(np.isfinite(x).all() for x in values), f'Nonfinite scores: {path}')
    return values


def validate_prior(root, prior, refs, frozen, indices, cal, dev):
    old = Path(prior['input_run'])
    archive = Path(prior['b4_archive'])
    require(sha(archive) == refs['B4_receipt'] == prior['b4_receipt_sha256'], 'B4 archive')
    views = old/'views.json'
    require(sha(views) == read_json(archive)['cloud_sha256']['views.json'], 'B4 views archive')
    entries = {entry['row']: entry for entry in read_json(views)['rows']}
    rows = frozen['rows']
    splits = [list(indices['train']), list(cal), list(dev)]
    for allowed, expected in zip(splits, ('train','calibration','development_test'), strict=True):
        part = [rows[i] for i in allowed]
        require(len({r['sample_id'] for r in part}) == len(part), 'Duplicate sample id')
        for i in allowed:
            row, paired = rows[i], entries[i]
            require(row['split'] == expected == paired['split'] and row['sample_id'] == paired['sample_id']
                    and row['expected_sha256'] == paired['media_sha256'] and row['archive_role'] == paired['role']
                    and row['label'] == paired['label'] == int(row['archive_role'] != 'real')
                    and row['dense_pts'] == paired['native_pts'], f'B4 row identity {i}')
    for field in ('ancestor_id','expected_sha256','sample_id'):
        sets = [{rows[i][field] for i in part} for part in splits]
        require(sum(map(len, sets)) == len(set.union(*sets)), f'Cross-split {field} overlap')
    require(all(rows[i]['archive_role'] == 'real' for i in cal) and len(cal) == 400, 'Calibration role')
    for name, reference in refs['endpoints'].items():
        folder = old/'models'/name
        for file, key in [('complete.json','receipt_sha256'),('latest.pt','checkpoint_sha256'),
                          ('scores.npz','scores_sha256')]:
            require(sha(folder/file) == reference[key], f'B4 archive identity {folder/file}')
        original_scores(folder/'scores.npz', cal, dev)
    return {'endpoint_files': 3*len(refs['endpoints']), 'rows': list(map(len,splits)), 'overlap': 0}


def batches_for(cfg, recipe, frozen, contract, refs, seed, direction, arm):
    batches, _, lrs, plan = schedule(cfg, recipe, frozen['rows'], seed, direction)
    ref = refs['endpoints'][f'{seed}-{direction}-{arm}-D']
    require(len(batches) == contract['updates'] and sum(map(len,batches)) == contract['visits']
            and plan['order_sha256'] == ref['order'] and plan['lr_sha256'] == ref['lr']
            and sorted(plan['visits_by_role'].values()) == [19280,19280], 'B4 training schedule')
    return batches, lrs, plan, ref


def score_paths(root, prior, seed, direction, arm):
    cell = f'{seed}-{direction}-{arm}'
    return {method: (Path(prior['input_run']) if method=='D' else root)/'models'/f'{cell}-{method}'/'scores.npz'
            for method in ('D','random','hard')}
