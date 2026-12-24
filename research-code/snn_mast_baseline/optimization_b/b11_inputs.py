"""B4 training metadata and B9 counts before lock; B10 cross-check and B6 O only after lock."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from b9_loss import random_positions
from b10_selection import digest, expand, schedule
from b11_flow import require


RECORDS = Path('research/records/2026-12-04-snn-propagation/optimization-b')
ROLES = {'H': 'HunyuanVideo', 'W': 'Wan2.1'}


def sha(path):
    result = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read(path, expected=None):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), f'Duplicate JSON key in {path.name}')
        return result
    if expected:
        require(sha(path) == expected, f'SHA mismatch: {path}')
    return json.loads(path.read_text(), object_pairs_hook=unique)


def train_rows(views):
    rows = {}
    groups = {}
    for record in views:
        if record['split'] != 'train':
            continue
        index, role, ancestor = record['row'], record['role'], record['ancestor_id']
        group = groups.setdefault(ancestor, set())
        require(type(index) is int and index >= 0 and index not in rows and ancestor and role not in group
                and role in ('real', *ROLES.values()) and record['label'] == int(role != 'real')
                and re.fullmatch('[0-9a-f]{64}', record['media_sha256']), 'Training role or row')
        group.add(role)
        rows[index] = dict(split='train', ancestor_id=ancestor, archive_role=role, label=record['label'],
                           media=record['media_sha256'])
    require(len(rows) == 1197 and len(groups) == 399 and all(len(group) == 3 for group in groups.values()),
            'Training triplets')
    real = sorted(row for row, item in rows.items() if item['label'] == 0)
    require(len({rows[row]['media'] for row in real}) == 399, 'Duplicate training real media')
    return rows, real


def metadata(snapshot, contract):
    section = contract['B']
    shared = Path(contract['run_root'])
    refs = read(snapshot/'training_contract.json')
    paths = refs['paths']
    b4, b9, b10 = Path(paths['input_run']), shared/section['counts'], shared/section['input']
    old = read(b10/'export/B10_RECEIPT.json', section['receipt_sha256'])
    require(sha(snapshot/'B10_RECEIPT.json') == section['receipt_sha256'] and old['exit_code'] == 0
            and old['commit'] == b10.name and old['run'] == str(b10) and old['audit']['train_O_available'] == 12
            and old['inputs']['b4_receipt'] == paths['b4_receipt_sha256'] == refs['weights']
            and old['inputs']['b4_reference'] == contract['inputs']['reference_sha256']
            and old['inputs']['b9_receipt'] == refs['b9_receipt'] and old['inputs']['b9_commit'] == refs['b9']['commit']
            and all(old['inputs'][key] == refs[key] for key in ('b6_inputs', 'b6_analysis')), 'B10 chain')
    baseline = read(Path(paths['b4_archive']), paths['b4_receipt_sha256'])
    views_hash = baseline['cloud_sha256']['views.json']
    rows, ids = train_rows(read(b4/'views.json', views_hash)['rows'])
    require(digest(ids) == old['audit']['train_real_sha256'], 'Real row ledger')
    cfg = read(b4/RECORDS/'B4_CONFIG.json', paths['b4_config_sha256'])
    cfg.update(read(b4/RECORDS/'B4_CONTRACT.json', cfg['contract_sha256']))
    recipe = read(b4/'frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json', cfg['train_config_sha256'])
    archive = read(b9/'receipt.json', refs['b9_receipt'])
    require(all(archive[key] == value for key, value in refs['b9'].items()) and archive['run'] == str(b9)
            and archive['config_sha256'] == sha(b9/RECORDS/'B9_CONFIG.json')
            and archive['commit'] == (b9/'commit').read_text().strip() and len(archive['models']) == 24,
            'B9 archive identity')
    return dict(b4=b4, b9=b9, b10=b10, b6=shared/section['train_O'], old=old, refs=refs, cfg=cfg, recipe=recipe,
                rows=rows, ids=ids, models=archive['models'], views_sha256=views_hash)


def batches_for(src, seed, source):
    rows, cfg = src['rows'], src['cfg']
    frozen = schedule(rows, cfg, src['recipe'], seed, source)
    def generator(*parts):
        token = '|'.join(map(str, (cfg['schedule_salt'], seed, *parts))).encode()
        return torch.Generator(device='cpu').manual_seed(int.from_bytes(sha256(token).digest()[:8], 'little'))
    streams = []
    for role in ('real', ROLES[source]):
        ids = sorted((row for row in rows if rows[row]['archive_role'] == role), key=lambda row: rows[row]['ancestor_id'])
        rng = generator(role, 'order')
        streams.append(iter([ids[position] for repeat in range(49)
                             for position in torch.randperm(len(ids), generator=rng).tolist()][:19280]))
    slots = generator('slots')
    batches, random_table = [], []
    selected = Counter()
    sizes = Counter()
    for step in range(1, 613):
        sizes_by_role = (32, 32)
        if step % 19 == 0:
            sizes_by_role = (22, 23) if step // 19 % 2 else (23, 22)
        pool = [next(stream) for stream, size in zip(streams, sizes_by_role) for position in range(size)]
        batch = [pool[position] for position in torch.randperm(len(pool), generator=slots).tolist()]
        labels = torch.tensor([rows[row]['label'] for row in batch])
        chosen = random_positions(labels, seed, source, step).tolist()
        require(len(set(chosen)) == 2 and all(rows[batch[position]]['label'] == 0 for position in chosen), 'Random slots')
        sizes[tuple(sizes_by_role)] += 1
        selected.update(batch[position] for position in chosen)
        batches.append(batch)
        random_table.append(chosen)
    order = [row for batch in batches for row in batch]
    exposure = Counter(row for row in order if rows[row]['label'] == 0)
    ledger = src['old']['audit']['schedules'][f'{seed}-{source}']
    require(sizes == {(32, 32): 580, (22, 23): 16, (23, 22): 16} and len(order) == 38560
            and all(frozen[key] == value for key, value in ledger.items()) and digest(order) == ledger['order']
            and digest(random_table) == ledger['random_table_sha256'] and selected == frozen['random']
            and Counter(order) == frozen['visits'] and exposure == frozen['real'] and set(exposure) == set(src['ids'])
            and Counter(exposure.values()) == {48: 271, 49: 128}, 'B4 order / B9 positions / B10 exposure')
    return dict(batches=batches, random=random_table, exposure=exposure, selected=selected,
                visits=Counter(order), ledger=ledger)


def ledger_for(src, schedule_data, name):
    ref = src['refs']['endpoints'][name + '-D']
    baseline = src['b4']/'models'/(name + '-D')
    require(sha(baseline/'complete.json') == ref['receipt_sha256'] and sha(baseline/'latest.pt') == ref['checkpoint_sha256'],
            'B4 D training identity')
    ledger = schedule_data['ledger']
    counts, hashes = {}, {}
    for method in ('hard', 'random'):
        cell = name + '-' + method
        record = src['models'][cell]
        require(record['name'] == cell and record['regime'] == method and record['weight'] == .25
                and record['commit'] == src['refs']['b9']['commit'] and record['initial'] == ref['initial_sha256']
                and record['baseline_checkpoint'] == ref['checkpoint_sha256'] and record['steps'] == 612
                and record['visits'] == 38560 and all(record[key] == value for key, value in ledger.items())
                and all(record[key] == ref[key] for key in ('order', 'lr')), f'B9 training identity: {cell}')
        hashes[method] = record['selection_sha256']
        raw = read(src['b9']/'models'/cell/'selection.json', hashes[method])
        counts[method] = dict(zip(src['ids'], expand(raw, schedule_data['exposure']).tolist()))
    require(all(counts['random'][row] == schedule_data['selected'][row] for row in src['ids']), 'B9 random ledger')
    return counts, hashes


def open_training(src, plans, schedules, seal):
    require(set(seal['plans']) == set(plans) and len(plans) == 12 and seal['phase'] == 'all_assignments_sealed',
            'All 12 assignments must be sealed before access')
    for name, plan in plans.items():
        payload = (json.dumps(plan, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
        require(sha256(payload).hexdigest() == seal['plans'][name], 'Unsealed assignment')
    for filename in ('training.json', 'training.npz'):
        require(sha(src['b10']/filename) == src['old']['cloud_sha256'][filename], f'B10 {filename}')
    with np.load(src['b10']/'training.npz', allow_pickle=False) as archive:
        require(np.array_equal(archive['real_ids'], src['ids']), 'B10 real axis')
        for name, plan in plans.items():
            key = name.rsplit('-', 1)[0]
            actual = [schedules[key]['exposure'][row] for row in src['ids']]
            require(np.array_equal(archive[key + '-exposures'], actual), 'Exposure mismatch')
            for method in ('hard', 'random'):
                require(np.array_equal(archive[name + '-' + method], plan[method]), 'B10 cumulative selections')
    require(sha(src['b6']/'analysis.json') == src['refs']['b6_analysis'], 'B6 archive')
    data = read(src['b6']/'inputs.json', src['refs']['b6_inputs'])
    return {name: {field: data['models'][name + '-D'][field] for field in
                   ('train', 'labels', 'train_sha256', 'checkpoint_sha256', 'schedule_sha256')} for name in plans}


def logits_for(src, name, record, schedule_data):
    baseline = name + '-D'
    ref = src['refs']['endpoints'][baseline]
    folder = src['b6']/'models'/baseline
    seal = read(folder/'train.json')
    train = folder/'train.npz'
    require(seal['cell'] == baseline and seal['input_sha256'] == src['refs']['b6_inputs']
            and seal['checkpoint_sha256'] == ref['checkpoint_sha256'] == record['checkpoint_sha256']
            and sha(train) == seal['data_sha256'] == src['old']['audit']['O_train_npz'][baseline], 'B6 input identity')
    saved = read(src['b4']/'models'/baseline/'schedule.json', record['schedule_sha256'])
    require(saved['visits_by_row'] == {str(row): value for row, value in schedule_data['visits'].items()}, 'Row visits')
    with np.load(train, allow_pickle=False) as data:
        indices = data['indices']
        require(indices.dtype.kind in 'iu' and indices.shape == (798,) and indices.tolist() == record['train']
                and sorted(schedule_data['visits']) == record['train'] and digest(indices) == record['train_sha256']
                == seal['train_sha256'] == src['refs']['b6_rows'][baseline], 'B6 training rows')
        labels = [src['rows'][row]['label'] for row in indices]
        require(labels == record['labels'] and Counter(labels) == {0: 399, 1: 399}, 'B6 labels')
        values = data['O'].astype(np.float64).reshape(-1)
    require(values.shape == (798,) and np.isfinite(values).all(), 'B6 logits')
    mapped = dict(zip(indices.tolist(), values.tolist()))
    with np.load(src['b10']/'training.npz', allow_pickle=False) as archive:
        require(np.array_equal([mapped[row] for row in src['ids']], archive[baseline + '-O']), 'B10 / B6 real O')
    return mapped
