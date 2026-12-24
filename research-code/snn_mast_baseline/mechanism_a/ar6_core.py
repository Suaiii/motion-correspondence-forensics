"""A-R6 immutable inputs and compact artifacts. No queue or model imports."""
import csv
import hashlib
import json
import os
import shutil
import tarfile
from itertools import product
from pathlib import Path

import numpy as np


def check(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path, expected=None):
    with path.open('rb') as f:
        result = hashlib.file_digest(f, 'sha256').hexdigest()
    check(expected is None or result == expected, f'hash mismatch {path}')
    return result


HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
RUN = CODE.parent
RECORD = Path('research/records/2026-12-04-snn-propagation')
JOINT = RECORD / 'joint-ab'
DOC = CODE / RECORD / 'mechanism-a'
CONFIG = DOC / 'AR6_CONFIG_20261222.json'
CFG = read(CONFIG)
C = CFG['contract']
A = C['A']
SHARED = read(CODE / JOINT / 'ROUND_TRANSFER_20261215.json')['read_only']
B4 = Path(SHARED['input_run'])
OLD = Path(C['run_root']) / A['input']
REF_FILE = CODE / JOINT / 'ar5-b9/B4_D_REFERENCE.json'
REFERENCE = read(REF_FILE)
OLD_RECEIPT = CODE / RECORD / A['receipt']
R5 = read(OLD_RECEIPT)
SEEDS = tuple(C['seeds'])
DIRECTIONS = ('H', 'W')
ARMS = tuple(C['arms'])
CELLS = tuple(product(SEEDS, DIRECTIONS, ARMS))
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
KINDS = ('fpr', 'seen', 'held')
TIERS = ('zero', 'low', 'high')
TARGETS = (('0.05', 21), ('0.01', 5))
CONDITIONS = tuple(A['conditions'])
PAIRS = tuple(tuple(s.split('-')) for s in CFG['comparisons'])
SPLITS = ('train', 'calibration', 'development_test')


def label(cell):
    return '-'.join(map(str, cell))


def free():
    return shutil.disk_usage(RUN).free


def check_run():
    """Fail closed on a stale snapshot, a local checkout or a changed contract."""
    check(Path.cwd() == Path(C['project']) and CODE.name == 'code' and
          RUN.parent == (Path(C['run_root']) / A['output']).resolve(), 'private snapshot path')
    meta = read(RUN / 'manifest.json')
    check(meta['remote'] == meta['commit'] == RUN.name and meta['release'] == CFG['release'] and
          meta['base'] == A['base'] and meta['branch'] == A['branch'] and not C['training_allowed'], 'release')
    for group, commit in [('code', RUN.name), ('control', CFG['release'])]:
        tar = RUN / f'{group}.tar'
        sha(tar, meta[group + '_sha256'])
        with tarfile.open(tar) as archive:
            check(archive.pax_headers['comment'] == commit, 'git archive commit')
            files = {m.name for m in archive if m.isfile()}
            base = RUN / group
            check(files == {str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()}, 'snapshot members')
            for name in files:
                check(archive.extractfile(name).read() == (base / name).read_bytes(), name)
    control = RUN / 'control' / JOINT / 'ar6-b10'
    for name, seal in CFG['control_sha256'].items():
        sha(control / name, seal)
    spec = read(control / 'ROUND.json')
    check({k: v for k, v in spec.items() if k != 'B'} == C, 'total control contract')
    sha(CONFIG, meta['config_sha256'])
    sha(OLD_RECEIPT, A['receipt_sha256'])
    sha(CODE / JOINT / 'ROUND_TRANSFER_20261215.json', C['inputs']['read_only_sha256'])
    sha(REF_FILE, C['inputs']['reference_sha256'])
    sha(Path(SHARED['helper']), SHARED['helper_sha256'])
    for name, seal in CFG['source_digests'].items():
        sha(B4 / 'frozen-trainer' / name, seal)
    return meta


def atomic(path, writer, binary=False):
    check(RUN in path.resolve().parents and CODE.name == 'code', 'output path')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    with tmp.open('xb' if binary else 'x') as out:
        writer(out)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def report(path, obj):
    atomic(path, lambda f: json.dump(obj, f, allow_nan=False, indent=2, default=plain))


def save(path, **data):
    atomic(path, lambda f: np.savez(f, **data), True)


def table(path, rows):
    def write(f):
        output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        output.writeheader()
        output.writerows(rows)
    atomic(path, write)
    return dict(rows=len(rows), sha256=sha(path))


def sealed(path, key):
    sha(path, key)
    return read(path)


def indices(found, expected, why):
    a = np.asarray(found)
    check(a.ndim == 1 and a.dtype.kind in 'iu' and len(np.unique(a)) == len(a) and
          np.array_equal(a, expected), 'index mismatch ' + why)


def negative(rows):
    x = np.array(rows)
    for bad in (x[::-1], x[:-1], np.r_[x[0], x[:-1]], x + 1):
        try:
            indices(bad, x, 'negative')
        except ValueError:
            continue
        raise AssertionError('changed row identity was accepted')
    return 4


def view_index():
    entries = sealed(B4 / 'views.json', R5['provenance']['views_sha256'])['rows']
    views = {v['row']: v for v in entries}
    check(len(entries) == len(views) == 4576, 'unique global ids')
    splits = {s: np.array(sorted(i for i, v in views.items() if v['split'] == s)) for s in SPLITS}
    check([len(v) for v in splits.values()] == [1197, 400, 2979], 'split lengths')
    return views, splits


def panel(n, views):
    item = SHARED['source_index'][str(n)]
    path = Path(SHARED['panel_path']) / item['file']
    sha(path, item['sha256'])
    ids = np.load(path, allow_pickle=False)
    check(digest(ids.astype('<i8').tobytes()) == item['le_i64'], 'panel identity')
    by_pair = {(views[i]['ancestor_id'], views[i]['role']): i for i in ids}
    order = sorted({a for a, r in by_pair})
    check(len(ids) == len(by_pair) == 3*n and len(order) == n, 'panel triplets')
    return np.asarray([[by_pair[g, role] for g in order] for role in ROLES])


def tier(moved):
    return np.searchsorted([0, 11], moved, side='left')


def positions(phase, expected):
    path = OLD / phase / 'fields.npz'
    sha(path, R5['fields'][phase]['field_sha256'])
    with np.load(path, allow_pickle=False) as d:
        rows = d['rows']
        indices(rows, expected, phase)
        return rows, d['aligned'], d['sham'], d['valid']


def archive(cell, method, splits):
    check(method in ('D', 'aligned'), 'archived method')
    tag = label(cell) + '-' + method
    path = (B4 if method == 'D' else OLD) / 'models' / tag
    seal = (REFERENCE['endpoints'] if method == 'D' else R5['trained'])[tag]
    sha(path / 'scores.npz', seal['scores_sha256'])
    with np.load(path / 'scores.npz', allow_pickle=False) as data:
        indices(data['cal_indices'], splits['calibration'], tag)
        indices(data['dev_indices'], splits['development_test'], tag)
        cal, dev = data['calibration'], data['original']
    check(cal.shape == (400,) and dev.shape == (2979,) and np.isfinite(cal).all() and
          np.isfinite(dev).all(), 'archived score dimensions')
    return cal, dev


def cuts(cal):
    return [float(np.sort(cal)[-rank]) for _, rank in TARGETS]
