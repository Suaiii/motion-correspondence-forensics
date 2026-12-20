"""Verify B6 source artifacts and bind the frozen training/held-out rows."""

import hashlib
from itertools import product
from pathlib import Path
import shutil
from time import perf_counter

from b3_data import DOCS, report, tensor_sha
from b3_train import old_config
from b4_protocol import context as b4_context, inputs as b4_inputs, schedule
from b5_data import load_scores
from readout import CACHE, HELPER, read_json, require, sha
import numpy as np
import torch

HEADS = ('O', 'P', 'Z')
TARGETS = ('H', 'W')
ARMS = ('i1d1', 'i1d0')


def ids_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def free_space(root, cfg):
    free = shutil.disk_usage(root).free
    require(free >= sum(cfg[k] for k in ('minimum_free_bytes','a_reserve_bytes','b_allowance_bytes')),
            f'Insufficient B6 headroom: {free} bytes. Stop and report.')
    return free


def context(root):
    path = root / DOCS / 'B6_CONFIG.json'
    cfg = read_json(path)
    transfer = path.with_name('B6_TRANSFER_20261215.json')
    require(sha(transfer) == cfg['transfer_sha256'], 'Transfer contract digest')
    common = read_json(transfer)
    cfg.update({k: value for k,value in common.items() if k not in ('AR2','B6')})
    cfg.update(common['B6'])
    require(root.resolve() == Path(cfg['output_run']).resolve(), 'B6 run path')
    free_space(root, cfg)
    return cfg, dict(commit=(root/'commit').read_text().strip(), config_sha256=sha(path))


def cells(cfg):
    require(tuple(cfg['arms']) == ARMS and tuple(cfg['training_direction']) == TARGETS, 'Frozen cell order')
    return product(cfg['seeds'], TARGETS, ARMS)


def name(cell):
    return '-'.join(map(str, (*cell,'D')))


def prepare(root, cfg, key):
    started = perf_counter()
    reference = cfg['read_only']
    prior = Path(reference['input_run'])
    settings, b4key = b4_context(prior)
    official = Path(reference['b4_archive'])
    require(sha(official) == reference['b4_receipt_sha256'] and
            b4key['config_sha256'] == reference['b4_config_sha256'] and
            sha(CACHE) == reference['dense_sha256'] and
            HELPER == Path(reference['helper']) and sha(HELPER) == reference['helper_sha256'],
            'B4 frozen source identity')
    archive = read_json(official)
    frozen, indices, layouts, panel = b4_inputs(prior, settings)
    require(panel == reference['source_index'] == archive['panel'] and cfg['role_order'] == settings['role_order'],
            'B4 panel/role contract')
    dev = np.sort(layouts['993'].ravel())
    cal = indices['calibration']
    rows = frozen['rows']
    require(len(cal)==400 and len(dev)==2979 and len(indices['train'])==1197, 'Frozen split denominators')
    selected = set(indices['train']) | set(cal) | set(dev)
    known = {}
    for i in selected:
        row = rows[i]
        require(row['label']==int(row['archive_role']!='real') and bool(row['expected_sha256']) and
                bool(row['sample_id']), 'Cached row identity')
        for field in ('ancestor_id','expected_sha256'):
            identity = (field, row[field])
            require(known.setdefault(identity,row['split'])==row['split'], 'Cross-split identity')
    require(len({rows[i]['sample_id'] for i in selected})==len(selected) and
            {rows[i]['archive_role'] for i in cal}=={'real'}, 'Duplicate sample or calibration role')

    b5_record = root / DOCS / 'B5_RECEIPT.json'
    require(sha(b5_record)==cfg['b5_receipt_sha256'], 'B5 receipt identity')
    b5_receipt = read_json(b5_record)
    b5 = Path(cfg['b5_run'])
    require(str(b5)==b5_receipt['run'] and sha(b5/'inputs.json')==b5_receipt['cloud_sha256']['inputs.json'],
            'B5 original input identity')
    b5_input = read_json(b5/'inputs.json')
    require(b5_input['dev']==dev.tolist() and b5_input['cal']==cal.tolist() and
            b5_input['layout_roles']==cfg['role_order'] and b5_input['layouts']=={p: x.tolist() for p,x in layouts.items()}
            and all(b5_input['ancestors'][str(i)]==rows[i]['ancestor_id'] and
                    b5_input['samples'][str(i)]==rows[i]['sample_id'] for i in dev), 'B5 global rows and identities')

    recipe = old_config(prior, settings)
    models = {}
    plans = {}
    for cell in cells(cfg):
        seed, direction, arm = cell
        model = prior/'models'/name(cell)
        endpoint = read_json(model/'complete.json')
        receipt = archive['models'][name(cell)]
        require(all(receipt[k]==v for k,v in endpoint.items()) and
                all(endpoint[k]==v for k,v in b4key.items()) and
                (endpoint['seed'],endpoint['direction'],endpoint['arm'],endpoint['regime'])==(*cell,'D') and
                endpoint['steps']==cfg['step'] and endpoint['visits']==cfg['visits'] and
                sha(model/'complete.json')==receipt['receipt_sha256'] and
                sha(model/'latest.pt')==receipt['checkpoint_sha256'] and
                sha(model/'scores.npz')==receipt['scores_sha256'], f'Frozen endpoint: {name(cell)}')
        slot = (seed, direction)
        if slot not in plans:
            batches, _, _, plan = schedule(settings, recipe, rows, seed, direction)
            row_order = tensor_sha(torch.cat(batches))
            require(row_order==plan['order_sha256'], 'Reconstructed training order')
            plans[slot] = plan
        plan = plans[slot]
        saved = read_json(model/'schedule.json')
        by_row = {str(i): n for i,n in plan['visits_by_row'].items()}
        require(saved['visits_by_row']==by_row and saved['order']==endpoint['order']==plan['order_sha256']
                and saved['visits_by_role']==plan['visits_by_role'] and saved['short_by_row']=={}
                and sum(by_row.values())==cfg['visits'], f'Saved training row ledger: {name(cell)}')
        train = sorted(map(int,by_row))
        fake = cfg['target'][direction]
        expected = [int(i) for i in indices['train'] if rows[i]['archive_role'] in ('real',fake)]
        require(train==sorted(expected) and len(train)==cfg['fit_rows_per_probe'] and
                all(by_row[str(i)]>0 for i in train)
                and {rows[i]['ancestor_id'] for i in train if rows[i]['archive_role']=='real'}==
                    {rows[i]['ancestor_id'] for i in train if rows[i]['archive_role']==fake},
                'Probe training rows must match visited ancestors, roles and labels')

        predictions = load_scores(model/'scores.npz',dev,cal)
        b5_model = b5/'models'/name(cell)
        b5_end = read_json(b5_model/'complete.json')
        require(b5_end['frozen_scores_sha256']==receipt['scores_sha256'] and
                b5_end['frozen_checkpoint_sha256']==receipt['checkpoint_sha256'] and
                sha(b5_model/'scores.npz')==b5_end['scores_sha256'], 'B5 replay artifact identity')
        with np.load(b5_model/'scores.npz',allow_pickle=False) as old:
            require(np.array_equal(old['dev_indices'],dev) and np.array_equal(old['cal_indices'],cal)
                    and np.array_equal(old['00_dev'],predictions['original'])
                    and np.array_equal(old['00_cal'],predictions['calibration']), 'B5 original logits')
        models[name(cell)] = dict(train=train, labels=[rows[i]['label'] for i in train],
            train_sha256=ids_hash(train), checkpoint_sha256=receipt['checkpoint_sha256'],
            scores_sha256=receipt['scores_sha256'], schedule_sha256=sha(model/'schedule.json'),
            b5_original_scores_sha256=b5_end['scores_sha256'], cutoffs=receipt['cutoffs'])

    ordered = ''.join(x['checkpoint_sha256'] for x in models.values())
    weight_sha = hashlib.sha256(ordered.encode('ascii')).hexdigest()
    require(len(models)==cfg['gpu_frozen_endpoints'] and weight_sha==reference['weights_sha256_of_concatenated_hex'],
            'Pinned D weight list identity')
    report(root/'inputs.json', dict(**key, models=models, panel=panel, dev=dev.tolist(), cal=cal.tolist(),
        layouts={p: x.tolist() for p,x in layouts.items()}, weight_sha256=weight_sha,
        b4_archive_sha256=sha(official), b5_inputs_sha256=sha(b5/'inputs.json'),
        free_bytes=free_space(root,cfg), seconds=perf_counter()-started))


def load_inputs(root, key):
    source = read_json(root/'inputs.json')
    require(all(source[k]==v for k,v in key.items()), 'B6 input transaction identity')
    return source


def panel_positions(source, panel):
    layout = np.asarray(source['layouts'][panel])
    dev = np.asarray(source['dev'])
    position = np.searchsorted(dev,layout)
    require(np.array_equal(dev[position],layout), 'Global panel row join')
    return position
