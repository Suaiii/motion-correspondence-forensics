"""Read and authenticate B4, B6 and B9 archives for the CPU-only B10 audit."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from b10_selection import describe, digest, expand, metadata, overlaps, repeated_top, schedule
from b10_stats import ARMS, METHODS, RANKS, SEEDS, SOURCES, align, require


DOCS = Path('research/records/2026-12-04-snn-propagation/optimization-b')
GENERATORS = ('HunyuanVideo', 'Wan2.1')


def sha(path):
    hasher = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def unique_keys(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), 'Duplicate JSON key')
    return data


def read(path, expected=None):
    if expected is not None:
        require(sha(path) == expected, f'Archive digest mismatch: {path}')
    return json.loads(path.read_text(), object_pairs_hook=unique_keys)


def sources(snapshot):
    cfg = read(snapshot/'B10_CONFIG.json')
    for file, expected in cfg['release_sha256'].items():
        require(sha(snapshot/file) == expected, f'Control release changed: {file}')
    contract = read(snapshot/'ROUND.json')
    section = contract['B']
    shared = Path(contract['run_root'])
    require(Path.cwd() == Path(contract['project']) and shared/section['output'] == Path(cfg['run'])
            and section['base'] == cfg['base'] and section['gpu'] == 'forbidden' and not contract['training_allowed']
            and not cfg['gpu'] and not cfg['training'] and cfg['bit_order'] == list(METHODS)
            and contract['seeds'] == list(SEEDS) and contract['arms'] == list(ARMS)
            and contract['source_to_held'] == {'H':'W', 'W':'H'} and contract['panels_in_order'] == [989, 993]
            and contract['strict_greater_descending_ranks'] == dict(RANKS), 'B10 contract')
    prior = read(snapshot/'ROUND_TRANSFER_20261215.json', contract['inputs']['read_only_sha256'])['read_only']
    refs = read(snapshot/'B4_D_REFERENCE.json', contract['inputs']['reference_sha256'])
    b4 = Path(prior['input_run'])
    b6, b9 = shared/section['train_O'], shared/section['input']
    b4_receipt = read(Path(prior['b4_archive']), prior['b4_receipt_sha256'])
    require(prior['b4_receipt_sha256'] == refs['B4_receipt'] and len(refs['endpoints']) == 12
            and sha(Path(prior['helper'])) == prior['helper_sha256'], 'D reference')
    b4_cfg = read(b4/DOCS/'B4_CONFIG.json', prior['b4_config_sha256'])
    b4_cfg.update(read(b4/DOCS/'B4_CONTRACT.json', b4_cfg['contract_sha256']))
    recipe = read(b4/'frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json', b4_cfg['train_config_sha256'])
    old_round = read(snapshot/'B9_ROUND.json', cfg['prior_round_sha256'])
    require(old_round['bootstrap']['draws'] == contract['bootstrap']['draws'] == 4000 and
            old_round['bootstrap']['seed'] == contract['bootstrap']['seed'] == 5107103, 'Paired draws')
    short = read(snapshot/Path(section['receipt']).name, section['receipt_sha256'])
    receipt = read(b9/'receipt.json', short['independent_verification']['receipt_sha256'])
    require(receipt['commit'] == short['commit'] == (b9/'commit').read_text().strip()
            and receipt['run'] == short['run'] == str(b9)
            and receipt['config_sha256'] == short['config_sha256'] == sha(b9/DOCS/'B9_CONFIG.json')
            and len(receipt['models']) == 24 and read(b9/'queue-exit.json')['exit_code'] == 0
            and all(entry['exit_code'] == 0 for logs in receipt['execution'].values() for entry in logs), 'B9 run')
    for file, expected in receipt['evidence_sha256'].items():
        require(sha(b9/file) == expected, f'B9 {file}')
    require(read(b9/'verified.json') == receipt['verification'] and
            receipt['verification']['analysis_sha256'] == short['analysis']['sha256'] and
            set(read(b9/'first-block.json')['models']) == {name for name in receipt['models'] if name.startswith('101-')},
            'B9 first block or verification')
    b6_report = read(snapshot/'B6_RECEIPT.json', cfg['b6_receipt_sha256'])
    b6_analysis = read(b6/'analysis.json', section['train_O_analysis_sha256'])
    b6_sha = b6_analysis['input_sha256']
    require(b6_sha == b6_report['cloud_sha256']['inputs.json'], 'B6 inputs seal')
    b6_input = read(b6/'inputs.json', b6_sha)
    return dict(cfg=cfg, contract=contract, prior=prior, refs=refs, b4=b4, b6=b6, b9=b9,
                b4_cfg=b4_cfg, recipe=recipe, b4_receipt=b4_receipt, receipt=receipt,
                b6_input=b6_input, b6_sha=b6_sha, b6_report=b6_report)


def group_roles(rows, indices, split, roles, size):
    groups = defaultdict(dict)
    require(len(set(indices)) == len(indices) == len(roles) * size, 'Duplicate or missing row')
    for index in indices:
        row = rows[index]
        role = row['archive_role']
        group = groups[row['ancestor_id']]
        require(row['split'] == split and role in roles and role not in group and
                row['label'] == int(role != 'real'), 'Wrong split, ancestor, role or label')
        group[role] = index
    require(len(groups) == size and all(set(group) == set(roles) for group in groups.values()), 'Broken triplet')
    return np.array([[groups[key][role] for key in sorted(groups)] for role in roles])


def cohorts(src):
    import torch

    prior, cfg = src['prior'], src['b4_cfg']
    dense = Path(prior['dense'])
    require(sha(dense) == prior['dense_sha256'] == cfg['cache_sha256'], 'Dense cache SHA')
    cache = torch.load(dense, map_location='cpu', weights_only=True, mmap=True)
    views = read(src['b4']/'views.json', src['b4_receipt']['cloud_sha256']['views.json'])['rows']
    require(len(cache['rows']) == 4597 and len(views) == len({view['row'] for view in views}) == 4576,
            'Row ledger size')
    rows, samples, splits = {}, {}, defaultdict(list)
    for entry in views:
        index = entry['row']
        require(type(index) is int and 0 <= index < len(cache['rows']), 'Invalid global row')
        row = cache['rows'][index]
        require(entry['role'] == row['archive_role'] and entry['media_sha256'] == row['expected_sha256']
                and re.fullmatch('[0-9a-f]{64}', entry['media_sha256']) and entry['native_pts'] == row['dense_pts']
                and all(entry[field] == row[field] for field in ('sample_id','label','split','ancestor_id'))
                and row['sample_id'] not in samples, 'B4 row provenance')
        samples[row['sample_id']] = index
        splits[row['split']].append(index)
        rows[index] = row
    for field in ('ancestor_id', 'expected_sha256', 'sample_id'):
        sets = [{rows[index][field] for index in indices} for indices in splits.values()]
        require(len(sets) == 3 and sum(map(len, sets)) == len(set.union(*sets)), f'Cross-split {field}')
    roles = ('real', *GENERATORS)
    train = group_roles(rows, splits['train'], 'train', roles, 399)
    cal = np.array(sorted(splits['calibration']))
    group_roles(rows, cal, 'calibration', ('real',), 400)
    dev = np.array(sorted(splits['development_test']))
    layouts = {}
    for panel, item in prior['source_index'].items():
        path = Path(prior['panel_path'])/item['file']
        require(sha(path) == item['sha256'], 'Panel file SHA')
        indices = np.load(path, allow_pickle=False)
        require(indices.dtype.str == '<i8' and digest(indices) == item['le_i64'], 'Panel vector')
        layouts[panel] = group_roles(rows, indices, 'development_test', roles, int(panel))
        require(np.array_equal(layouts[panel], src['b6_input']['layouts'][panel]), 'B6 panel pairing')
    require(set(layouts['989'].ravel()) < set(layouts['993'].ravel()) == set(dev)
            and np.array_equal(cal, src['b6_input']['cal']) and np.array_equal(dev, src['b6_input']['dev']), 'Nesting')
    ledger = {}
    qualification = Path(src['cfg']['qualification'])
    require(sha(qualification) == cfg['qualification_sha256'], 'Metadata digest')
    with qualification.open() as stream:
        for record in map(json.loads, stream):
            index = samples.get(record['sample_id'])
            if index is not None and record['eligible']:
                require(index not in ledger and all(rows[index][field] == record[field] for field in
                        ('expected_sha256','ancestor_id','split','archive_role','label')), 'Metadata mapping')
                ledger[index] = record
    require(ledger.keys() == rows.keys(), 'Qualification coverage')
    ids = np.sort(train[0])
    motion = {int(index):float(cache['trajectory'][index, 0]) for index in ids}
    fields = metadata(ledger, motion, ids)
    media = Counter(row['expected_sha256'] for row in rows.values())
    require(all(row['split'] == 'train' for row in rows.values() if media[row['expected_sha256']] > 1),
            'Unexpected repeated calibration/development file')
    return dict(rows=rows, cal=cal, dev=dev, real=ids, layouts=layouts, fields=fields,
                duplicates=sum(count > 1 for count in media.values()))


def train_logits(src, name, ref, model, cohort, plan):
    record = src['b6_input']['models'][name]
    folder = src['b6']/'models'/name
    if not (folder/'train.json').is_file() or not (folder/'train.npz').is_file():
        return None, None
    seal = read(folder/'train.json')
    require(seal['input_sha256'] == src['b6_sha'] and seal['cell'] == name and
            seal['checkpoint_sha256'] == record['checkpoint_sha256'] == ref['checkpoint_sha256'] and
            seal['data_sha256'] == sha(folder/'train.npz') and record['scores_sha256'] == ref['scores_sha256'],
            f'B6 provenance {name}')
    state = {key:sha256(value.contiguous().numpy().tobytes()).hexdigest() for key, value in model.items()}
    require(sha256(json.dumps(state, sort_keys=True).encode()).hexdigest() == seal['model_state_sha256'],
            'B6 original head weight identity')
    with np.load(folder/'train.npz', allow_pickle=False) as data:
        ids, logits = data['indices'], data['O'].reshape(-1)
    labels = [cohort['rows'][index]['label'] for index in ids]
    require(ids.tolist() == record['train'] == sorted(plan['visits']) and len(ids) == 798
            and digest(ids) == record['train_sha256'] == seal['train_sha256'] == src['b6_report']['models'][name]['train_sha256']
            and labels == record['labels'] and Counter(labels) == {0:399, 1:399}
            and set(ids[np.asarray(labels) == 0]) == set(cohort['real']), 'Train indices or labels')
    return align(ids, logits, cohort['real']), seal['data_sha256']


def train_log(path, name, steps):
    lines = [line.split() for line in path.read_text().splitlines() if line.startswith(name + ' ')]
    require([int(line[1]) for line in lines] == steps and all(
            int(line[2]) == 64*int(line[1]) - 19*(int(line[1])//19) and
            np.isfinite([float(line[3]), float(line[4])]).all() for line in lines), f'Training log {name}')


def check_model(src, name, ref, plan, cohort):
    import torch

    seed, source, arm, method = name.split('-')
    original = method == 'D'
    folder = src['b4' if original else 'b9']/'models'/name
    record = read(folder/'complete.json', ref['receipt_sha256'] if original else None)
    pinned = src['b4_receipt' if original else 'receipt']['models'][name]
    require(all(pinned[field] == value for field, value in record.items()) and
            record['steps'] == 612 and record['visits'] == 38560 and record['order'] == ref['order'] == plan['order']
            and record['lr'] == ref['lr'] == plan['lr'] and
            record['initial_sha256' if original else 'initial'] == ref['initial_sha256'], f'Identity {name}')
    for file, key in [('latest.pt','checkpoint_sha256'), ('scores.npz','scores_sha256')]:
        require(sha(folder/file) == record[key] and (not original or record[key] == ref[key]), f'{name} {file}')
    state = torch.load(folder/'latest.pt', weights_only=True, map_location='cpu')
    require(state['step'] == 612 and state['visits'] == 38560 and state['next_batch'] is state['next_view'] is None
            and all(record[field] == value for field, value in state['identity'].items())
            and state['scheduler']['last_epoch'] == len(plan['boundaries'])
            and state['optimizer']['param_groups'][0]['lr'] == plan['final_lr']
            and state['cpu_rng'].numel() and len(state['cuda_rng']) and all(
                torch.isfinite(value).all().item() for value in state['model'].values()), f'Checkpoint {name}')
    if original:
        replay = src['receipt']['b4_replays'][name]
        saved = read(folder/'schedule.json', src['b6_input']['models'][name]['schedule_sha256'])
        require(record['regime'] == 'D' and record['short_visits'] == 0 and state['initial'] == ref['initial_sha256']
                and all(replay[field] == value for field, value in ref.items()) and replay['flips'] == 0
                and replay['max_abs_delta'] <= 1e-5 and saved['short_by_row'] == {}
                and saved['visits_by_row'] == {str(key):value for key, value in plan['visits'].items()}
                and saved['lr_boundaries'] == plan['boundaries'] and (seed != '101' or state['checkpoint_roundtrip']),
                f'B4 D schedule {name}')
        auxiliary = train_logits(src, name, ref, state['model'], cohort, plan)
    else:
        require(record == pinned and record['commit'] == src['receipt']['commit'] and record['name'] == name
                and record['regime'] == method and record['baseline_checkpoint'] == ref['checkpoint_sha256']
                and record['weight'] == .25 and record['random_table_sha256'] == plan['random_table_sha256']
                and record['max_abs_delta'] <= 1e-5 and record['flips'] == 0 and state['next_selection'] is None
                and state['resume_step'] == record['resume_step'] == (4 if seed == '101' else None), 'B9 endpoint')
        logs = src['b9']/'logs'
        if seed == '101':
            first = read(folder/'first.json')
            require(first['step'] == 4 and first['visits'] == 256 and
                    all(first[field] == value for field, value in state['identity'].items()), 'B9 restart')
            train_log(logs/f'first-{name}.log', name, [4])
        train_log(logs/f'train-{name}.log', name, [100, 200, 300, 400, 500, 600, 612])
        counts = read(folder/'selection.json', record['selection_sha256'])
        require(counts == {str(key):value for key, value in state['selected'].items()}, 'Checkpoint count ledger')
        if method == 'random':
            require(counts == {str(key):value for key, value in plan['random'].items()}, 'Random selection ledger')
        auxiliary = expand(counts, plan['real'])
    with np.load(folder/'scores.npz', allow_pickle=False) as data:
        require(len(data['cal_indices']) == 400 and len(data['dev_indices']) == 2979, 'Score file sizes')
        calibration = align(data['cal_indices'], data['calibration'], cohort['cal'])
        dev = align(data['dev_indices'], data['original'], cohort['dev'])
    thresholds = [float(np.sort(calibration)[-rank]) for _, rank in RANKS]
    require(thresholds == record['cutoffs' if original else 'thresholds'], 'Archived calibration threshold')
    return calibration, dev, auxiliary


def inspect(src, cohort):
    ids = cohort['real']
    scores, counts, summaries, training, ledgers, seals = {}, {}, {}, {}, {}, {}
    for seed, source in product(SEEDS, SOURCES):
        plan = schedule(cohort['rows'], src['b4_cfg'], src['recipe'], seed, source)
        require(set(ids) == set(plan['real']), 'Training real set mismatch')
        exposures = np.array([plan['real'][index] for index in ids])
        require(Counter(exposures.tolist()) == {48:271, 49:128}, 'Real training exposures')
        ledgers[f'{seed}-{source}'] = {field:plan[field] for field in ('order','lr','random_table_sha256')}
        training[f'{seed}-{source}-exposures'] = exposures
        for arm in ARMS:
            ref_name = f'{seed}-{source}-{arm}-D'
            ref = src['refs']['endpoints'][ref_name]
            for method in METHODS:
                key = seed, source, arm, method
                name = '-'.join(map(str, key))
                calibration, dev, auxiliary = check_model(src, name, ref, plan, cohort)
                scores[key] = calibration, dev
                if method == 'D':
                    logits, seals[name] = auxiliary
                    cutoff = float(np.sort(calibration)[-21])
                    if logits is not None:
                        training[name + '-O'] = logits
                    continue
                training[name] = counts[key] = auxiliary
                measured = describe(ids, auxiliary, exposures, logits, cutoff, cohort['fields'])
                archived = src['receipt']['models'][name]['concentration']
                require(all(abs(value - measured[field]) <= 1e-12 for field, value in archived.items()), 'B9 concentration')
                summaries[name] = measured
    training['real_ids'] = ids
    report = dict(schedules=ledgers, O_train_npz=seals, selections=summaries, overlaps=overlaps(ids, counts),
                  top10_across_seeds=repeated_top(ids, counts),
                  split_counts=[1197, 400, 2979], overlap=0, within_train_duplicate_sha_groups=cohort['duplicates'],
                  train_real_sha256=digest(ids), train_O_available=sum(value is not None for value in seals.values()))
    return scores, training, report


def panel_scores(cohort, scores, panel):
    selected = {}
    for key, (calibration, dev) in scores.items():
        roles = [0, 1, 2] if key[1] == 'H' else [0, 2, 1]
        selected[key] = calibration, align(cohort['dev'], dev, cohort['layouts'][panel][roles])
    return selected
