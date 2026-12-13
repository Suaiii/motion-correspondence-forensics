"""Read and validate the two frozen development panels before touching media."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
import torch

from core import CACHE, HELPER, PROJECT, ROOT, ROLES, SUMMARY, read, require, sha

ARMS = ('i1d1', 'i1d0', 'i0d1', 'i0d0')
VIEWS = ('original', 'crf23', 'crf32')


def array_sha(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def load_panel(config):
    for path, expected in (
        (CACHE, config['cache_sha256']),
        (CACHE.with_name('qualification.jsonl'), config['qualification_sha256']),
        (HELPER, config['helper_sha256']),
        (SUMMARY, config['overnight_summary_sha256']),
        (ROOT / config['reference'], config['reference_sha256']),
        (ROOT / config['joint'], config['joint_sha256']),
    ):
        require(sha(path) == expected, f'Frozen file hash differs: {path.name}')
    joint = read(ROOT / config['joint'])
    require(joint['arm_count'] == 56 and set(joint['panels']) == {'989', '993'},
            'Unexpected total-control result')
    reference = ROOT / config['reference']
    ref = read(reference)
    require(ref['paired_seeds'] == config['seeds'], 'Frozen seed order differs')
    data = torch.load(CACHE, map_location='cpu', weights_only=True, mmap=True)
    rows = data['rows']
    require(len(rows) == len({r['sample_id'] for r in rows}) == 4597
            and data['source']['exact_grid'], 'Frozen exact-grid cache identity')
    require(Counter(r['split'] for r in rows) ==
            {'train': 1197, 'calibration': 400, 'development_test': 3000},
            'Cache split counts differ')
    with CACHE.with_name('qualification.jsonl').open() as f:
        eligible = [r for r in map(json.loads, f) if r['eligible']]
    lookup = {r['sample_id']: r for r in eligible}
    require(len(lookup) == len(eligible) == len(rows), 'Qualification is not one-to-one')
    ancestors = defaultdict(set)
    file_splits = defaultdict(set)
    for row in rows:
        require(all(lookup[row['sample_id']].get(k) == v for k, v in row.items())
                and row['archive_role'] in ROLES
                and row['label'] == int(row['archive_role'] != 'real'), 'Qualification or label disagrees with cache')
        ancestors[row['ancestor_id']].add(row['split'])
        file_splits[row['expected_sha256']].add(row['split'])
    require(all(len(x) == 1 for x in ancestors.values()), 'Ancestor split leakage')
    panels = {}
    for n, entry in config['panels'].items():
        require(ref['indices'][n] == entry and joint['panels'][n]['ancestors'] == int(n),
                'Total-control panel entry changed')
        path = reference.with_name(entry['file'])
        require(sha(path) == entry['sha256'], 'Panel file digest changed')
        indices = np.load(path, allow_pickle=False)
        require(indices.shape == (3 * int(n),) and indices.dtype == np.dtype('<i8')
                and np.all(np.diff(indices) > 0) and indices[0] >= 0 and indices[-1] < len(rows)
                and entry['rows'] == len(indices) and array_sha(indices) == entry['le_i64'],
                'Panel row order or identity differs')
        groups = defaultdict(dict)
        for index in indices.tolist():
            row = rows[index]
            require(row['split'] == 'development_test' and len(file_splits[row['expected_sha256']]) == 1,
                    'Panel source crosses a split')
            group = groups[row['ancestor_id']]
            require(row['archive_role'] not in group, 'Duplicate role for panel ancestor')
            group[row['archive_role']] = index
        require(len(groups) == int(n) and all(set(x) == set(ROLES) for x in groups.values()),
                'Incomplete panel triplets')
        panels[n] = dict(indices=indices, groups=groups)
    base, superset = panels['989']['groups'], panels['993']['groups']
    require(all(superset.get(k) == v for k, v in base.items()), '989 is not nested in 993')
    calibration = [r for r in rows if r['split'] == 'calibration']
    require(len({r['ancestor_id'] for r in calibration}) == 400
            and all(r['archive_role'] == 'real' for r in calibration), 'Clean calibration identity')
    salt = config['selection_salt'] + '\0'
    pilot = sorted(base, key=lambda ident: (hashlib.sha256((salt + ident).encode()).digest(), ident))[:12]
    return data, lookup, panels, pilot


def model_reference(a3, original, a3_run, seed, arm):
    old = arm.startswith('i1')
    matrix = (original if old else a3)['matrix'][str(seed)][arm]
    frozen = matrix['checkpoints']['918'] if old else matrix
    root = PROJECT / (original['run'] if old else a3_run)
    stamp = root / 'curves' / f'seed{seed}' / arm / 'update918'
    receipt = read(stamp / 'receipt.json')
    require(receipt['seed'] == seed and receipt['arm'] == arm and receipt['update'] == 918
            and all(receipt[k] == frozen[k] for k in ('checkpoint_sha256', 'scores_sha256'))
            and (old or sha(stamp / 'receipt.json') == frozen['receipt_sha256']),
            'Frozen model receipt identity')
    require(sha(stamp / 'checkpoint.pt') == receipt['checkpoint_sha256']
            and sha(stamp / 'scores.npz') == receipt['scores_sha256'], 'Frozen endpoint file mismatch')
    with np.load(stamp / 'scores.npz', allow_pickle=False) as f:
        indices, logits, cal = (f[k].copy() for k in ('dev_indices', 'exact', 'calibration'))
    require(indices.shape == logits.shape == ((3000 if old else 2988),)
            and np.all(np.diff(indices) > 0) and np.isfinite(logits).all()
            and cal.shape == (400,) and np.isfinite(cal).all(), 'Frozen score layout')
    cuts = {}
    for alpha, rank in (('0.05', 21), ('0.01', 5)):
        cut = float(np.sort(cal)[-rank])
        require(cut == receipt['thresholds'][alpha]['threshold'], 'Original calibration order statistic differs')
        cuts[alpha] = cut
    return stamp, receipt, indices, logits, cal, cuts


def subset(indices, values, requested):
    local = np.searchsorted(indices, requested)
    require(np.all(local < len(indices)) and np.array_equal(indices[local], requested),
            'Global IDs have no corresponding frozen local rows')
    return values[local]
