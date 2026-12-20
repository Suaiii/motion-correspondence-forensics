"""Bind the B5 run to B4's immutable inputs and model identities."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import shutil
from time import perf_counter

from b3_bitrate import QUALIFICATION_SHA
from b3_data import DOCS, QUALIFICATION, report
from b4_protocol import context as b4_context, inputs as b4_inputs
from readout import CACHE, HELPER, read_json, require, sha
import numpy as np
import torch

ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
VIEWS = ('00', '10', '01', '11')
BITRATE = Path('runs/snn_ab_20261213_v1/opt_b/b3_coverage_484_v2/original-bitrate.json')
SCORES = ('original', 'short320', 'calibration', 'short_calibration')


def headroom(root, cfg):
    free = shutil.disk_usage(root).free
    require(free >= cfg['minimum_free_bytes'] + cfg['a_reserve_bytes'] + cfg['b_allowance_bytes'],
            f'Disk headroom exhausted ({free} bytes). Stop and report.')
    return free


def context(root):
    docs = root / DOCS
    path = docs / 'B5_CONFIG.json'
    cfg = read_json(path)
    contract = docs / 'B5_CONTRACT.json'
    require(sha(contract) == cfg['contract_sha256'], 'B5 contract identity')
    cfg.update(read_json(contract))
    expected_root = cfg.get('engineering_revision_run', cfg['output_run'])
    require(root.resolve() == Path(expected_root).resolve(), 'B5 output root')
    headroom(root, cfg)
    return cfg, dict(commit=(root / 'commit').read_text().strip(), config_sha256=sha(path))


def cells(cfg, regimes=('D', 'M')):
    return product(cfg['seeds'], cfg['training_direction'], cfg['arms'], regimes)


def cell_name(cell):
    return '-'.join(map(str, cell))


def load_scores(path, dev, cal):
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data['dev_indices'], dev) and np.array_equal(data['cal_indices'], cal),
                f'Score indices: {path}')
        scores = {key: data[key] for key in SCORES}
    for key, values in scores.items():
        expected = cal if 'calibration' in key else dev
        require(values.shape == expected.shape and values.dtype == np.float32 and np.isfinite(values).all(),
                f'Score shape, dtype or finite check: {key} {path}')
    return scores


def metadata(frozen, indices, layouts):
    rows = frozen['rows']
    selected = set(indices['train']) | set(indices['calibration']) | set(layouts['993'].ravel())
    by_split = {split: {rows[i]['ancestor_id'] for i in selected if rows[i]['split'] == split}
                for split in ('train', 'calibration', 'development_test')}
    require(len(selected) == 4576 and sum(map(len, by_split.values())) == len(set.union(*by_split.values()))
            and list(map(len, by_split.values())) == [399, 400, 993], 'Ancestor isolation')
    require(len({rows[i]['sample_id'] for i in selected}) == len(selected), 'Duplicate sample identity')
    media_groups = defaultdict(list)
    for i in selected:
        media_groups[rows[i]['expected_sha256']].append(int(i))
    repeated = sorted(sorted(group) for group in media_groups.values() if len(group) > 1)
    require(all({rows[i]['split'] for i in group} == {'train'} and
                len({rows[i]['archive_role'] for i in group}) == 1 for group in repeated),
            'Exact media duplication outside a single training role')
    require(all(rows[i]['label'] == int(rows[i]['archive_role'] != 'real') for i in selected)
            and all(rows[i]['archive_role'] == 'real' for i in indices['calibration']), 'Label or calibration role')
    return rows, repeated


def strata(cfg, frozen, indices, layouts, rows):
    bitrate = read_json(BITRATE)
    require(bitrate['panels'] == cfg['source_index'] and
            bitrate['qualification_sha256'] == sha(QUALIFICATION) == QUALIFICATION_SHA, 'Bitrate provenance')
    selected = set(indices['train']) | set(layouts['993'].ravel())
    samples = {rows[i]['sample_id']: i for i in selected}
    require(set(samples) == set(bitrate['values']), 'Bitrate scope')
    with QUALIFICATION.open() as stream:
        ledger = {}
        for row in map(json.loads, stream):
            sample = row['sample_id']
            if sample in samples and row['eligible']:
                require(sample not in ledger, 'Duplicate stream ledger key')
                ledger[sample] = row
    require(ledger.keys() == samples.keys(), 'Stream ledger coverage')
    for sample, i in samples.items():
        entry = ledger[sample]
        require(isinstance(entry['stream'], dict) and all(entry[field] == rows[i][field] for field in
                ('sample_id', 'split', 'ancestor_id', 'archive_role', 'label', 'expected_sha256')),
                f'Bitrate row identity at {i}')
    values = {
        'motion': {int(i): float(frozen['trajectory'][i, 0]) for i in selected},
        'bitrate': {int(i): bitrate['values'][sample] for sample, i in samples.items()},
    }
    cuts = {}
    for metric, by_row in values.items():
        cuts[metric] = {}
        for role in ROLES:
            train = [by_row[int(i)] for i in indices['train'] if rows[i]['archive_role'] == role]
            valid = [value for value in train if value is not None and np.isfinite(value)]
            require(len(train) == 399 and bool(valid), 'Stratum training denominator')
            cuts[metric][role] = dict(cut=np.quantile(valid, [1/3, 2/3]).tolist(), n=len(valid), missing=399-len(valid))
    return values, cuts


def prepare(root, cfg, key):
    started = perf_counter()
    prior = Path(cfg['input_run'])
    docs = root / DOCS
    locations = {name: docs / name for name in ('B4_CONTRACT.json', 'B4_REPLAY_20261214.json',
                 'B4_ARCHIVE_20261214.json', 'B4_RECEIPT.json')}
    locations.update({name: prior / 'export-5b63131/evidence' / name
                      for name in ('B4_989_PER_SEED.csv', 'B4_993_PER_SEED.csv')})
    locations.update({'result.json': prior / 'result.json', 'dense.pt': CACHE, 'short.pt': prior / 'short.pt',
                      'views.json': prior / 'views.json', 'original-bitrate.json': BITRATE})
    require(locations.keys() == cfg['prior_hashes'].keys() and all(
        sha(path) == cfg['prior_hashes'][name] for name, path in locations.items()), 'B4 input digest')
    require(sha(HELPER) == cfg['helper_sha256'], 'Public lock helper identity')
    b4, b4key = b4_context(prior)
    frozen, indices, layouts, evidence = b4_inputs(prior, b4)
    require(evidence == cfg['source_index'], 'B5 panel identity')
    rows, repeated = metadata(frozen, indices, layouts)
    for layout in layouts.values():
        require(all({rows[i]['archive_role'] for i in axis} == {role}
                    for role,axis in zip(b4['role_order'],layout,strict=True)), 'Computed panel role axis')
    dev, cal = np.sort(layouts['993'].ravel()), indices['calibration']
    allowed = np.r_[cal, dev]
    short = torch.load(prior / 'short.pt', weights_only=True, map_location='cpu', mmap=True)
    require(list(short['residual'].shape) == cfg['residual_shape'] and short['residual'].dtype == torch.float32
            and bool(short['covered'][allowed].all()), 'Short cache shape or coverage')
    view_record = read_json(prior / 'views.json')
    by_row = {row['row']: row for row in view_record['rows']}
    require(len(by_row) == len(view_record['rows']) == 4576, 'View receipt count')
    doses = {}
    for name, channels in (('pixel', slice(0, 5)), ('trajectory', slice(5, 7))):
        measures = []
        for block in np.array_split(allowed, 32):
            a = frozen['residual'][block, :, channels]
            b = short['residual'][block, :, channels]
            delta = (b-a).flatten(1)
            measures.extend(zip(delta.abs().mean(1).tolist(), delta.square().mean(1).sqrt().tolist(), strict=True))
        by_index = dict(zip(map(int, allowed), measures, strict=True))
        doses[name] = {}
        for split, ids in [('calibration', cal), *[(f'dev{n}', layout.ravel()) for n, layout in layouts.items()]]:
            for role in ROLES:
                subset = [by_index[int(i)] for i in ids if rows[i]['archive_role'] == role]
                if subset:
                    doses[name][f'{split}/{role}'] = dict(n=len(subset), element_mae=float(np.mean(subset, axis=0)[0]),
                                                        clip_rms_mean=float(np.mean(subset, axis=0)[1]))
    for i in allowed:
        row, view = rows[i], by_row[i]
        require(view['sample_id'] == row['sample_id'] and view['media_sha256'] == row['expected_sha256']
                and view['role'] == row['archive_role'] and view['label'] == row['label']
                and view['native_pts'] == row['dense_pts'] and view['split'] == row['split']
                and view['feature_max'] > 0 and view['pixel_max'] > 0, f'View pairing at {i}')
    result = read_json(prior / 'result.json')
    receipt = read_json(docs / 'B4_RECEIPT.json')
    archive = read_json(docs / 'B4_ARCHIVE_20261214.json')
    require(read_json(prior / 'queue-exit.json')['exit_code'] == 0 and archive['pass_checks']
            and archive['b_commit'] == cfg['b4_commit'] and result['panel'] == evidence == receipt['panel']
            and result['models'] == receipt['models'] and len(result['models']) == cfg['cpu_endpoints'],
            'B4 endpoint envelope')
    for cell in cells(cfg):
        name = cell_name(cell)
        model = prior / 'models' / name
        row = result['models'][name]
        endpoint = read_json(model / 'complete.json')
        require(all(endpoint[k] == value for k, value in b4key.items()) and
                (endpoint['seed'], endpoint['direction'], endpoint['arm'], endpoint['regime']) == cell
                and all(row[k] == value for k, value in endpoint.items())
                and sha(model / 'complete.json') == row['receipt_sha256']
                and sha(model / 'latest.pt') == row['checkpoint_sha256']
                and sha(model / 'scores.npz') == row['scores_sha256'], f'B4 endpoint identity: {name}')
        scores = load_scores(model / 'scores.npz', dev, cal)
        require([float(np.sort(scores['calibration'])[-rank]) for rank in cfg['strict_greater_ranks'].values()]
                == row['cutoffs'], f'B4 thresholds: {name}')
    values, cuts = strata(cfg, frozen, indices, layouts, rows)
    state = dict(**key, panels=evidence, dev=dev.tolist(), cal=cal.tolist(),
                 layout_roles=b4['role_order'], layouts={name: ids.tolist() for name, ids in layouts.items()},
                 ancestors={str(i): rows[i]['ancestor_id'] for i in dev},
                 samples={str(i): rows[i]['sample_id'] for i in dev},
                 within_train_exact_media_groups=repeated, strata=values, cuts=cuts, doses=doses, endpoints=cfg['cpu_endpoints'],
                 prior_hashes=cfg['prior_hashes'], free_bytes=headroom(root, cfg), seconds=perf_counter()-started)
    report(root / 'inputs.json', state)
