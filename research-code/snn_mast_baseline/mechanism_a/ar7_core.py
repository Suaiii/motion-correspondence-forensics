"""A-R7 input contract and sealed files. No imports from GPU or analysis workers."""
from pathlib import Path
import tarfile
import numpy as np

# Shared B4 index and atomic I/O are unchanged. ar6_core has no execution side effects.
from ar6_core import (ARMS, B4, CELLS, CODE, DIRECTIONS, DOC, HERE, JOINT, KINDS, RECORD,
                      REFERENCE, REF_FILE, ROLES, RUN, SEEDS, SHARED, SPLITS, TARGETS,
                      archive, check, cuts, digest, free, indices, label, negative, panel,
                      read, report, save, sealed, sha, table, view_index)

CONFIG = DOC / 'AR7_CONFIG_20261223.json'
CFG = read(CONFIG)
C = CFG['contract']
A = C['A']
CONDITIONS = tuple(A['conditions'])
PAIRS = tuple(tuple(p.split('-')) for p in CFG['comparisons'])
PREV = Path(C['run_root']) / A['input']
PREV_RECEIPT = CODE / RECORD / A['receipt']
R6 = sealed(PREV_RECEIPT, A['receipt_sha256'])
EXPORT = RUN / 'export'
LAYERS = ('history', 'v', 'activation', 'fusion', *(f'block{i}' for i in range(1,9)),
          'gate_map', 'gate_stats')
STATS = ('mean', 'max', 'sd')
DOSE = ('abs_activation', 'changed', 'nonzero', 'increased', 'decreased')


def check_run():
    check(Path.cwd() == Path(C['project']) and CODE.name == 'code' and
          RUN.parent == (Path(C['run_root']) / A['output']).resolve(), 'private cloud snapshot')
    meta = read(RUN / 'manifest.json')
    check(meta['commit'] == meta['remote'] == RUN.name and meta['branch'] == A['branch'] and
          meta['base'] == A['base'] and meta['release'] == CFG['release'], 'run identity')
    for sub, commit in [('code', RUN.name), ('control', CFG['release'])]:
        path = RUN / (sub + '.tar')
        sha(path, meta[sub + '_sha256'])
        with tarfile.open(path) as src:
            check(src.pax_headers['comment'] == commit, 'Git archive anchor')
            files = {f.name for f in src if f.isfile()}
            root = RUN / sub
            check(files == {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}, 'source membership')
            for f in files:
                check(src.extractfile(f).read() == (root / f).read_bytes(), f)
    control = RUN / 'control' / JOINT
    for name, seal in CFG['control_sha256'].items():
        sha(control / name, seal)
    spec = read(control / 'ar7-b11/ROUND.json')
    check({k:v for k,v in spec.items() if k != 'B'} == C and not C['training_allowed'] and
          not C['independent_panel_allowed'] and A['gpu']=='locked_frozen_inference_only', 'scope')
    prev = sealed(control/'ar6-b10/ROUND.json', C['inputs']['previous_sha256'])
    check(all(A[name]==prev[name] for name in ('bootstrap','panels_in_order','calibration_real',
              'strict_greater_descending_ranks')) and tuple(C['seeds']) == SEEDS and tuple(C['arms']) == ARMS
          and A['primary'] == CFG['comparisons'][0] and A['secondary_age'] == CFG['comparisons'][1], 'shared contract')
    sha(CONFIG, meta['config_sha256'])
    sha(PREV_RECEIPT, A['receipt_sha256'])
    sha(DOC/'AR6_CONFIG_20261222.json', R6['manifest']['config_sha256'])
    sha(DOC/'AR5_RECEIPT_20261222.json', prev['A']['receipt_sha256'])
    sha(CODE/JOINT/'ROUND_TRANSFER_20261215.json', C['inputs']['read_only_sha256'])
    sha(REF_FILE, C['inputs']['reference_sha256'])
    sha(Path(SHARED['helper']), SHARED['helper_sha256'])
    for name, seal in CFG['source_digests'].items():
        sha(B4/'frozen-trainer'/name, seal)
    return meta


def groups(views, splits, direction):
    out = {'cal': np.arange(len(splits['calibration']))}
    for n in A['panels_in_order']:
        ordered = panel(n, views)
        rows = ordered if direction=='H' else ordered[[0,2,1]]
        dev = splits['development_test']
        ix = np.searchsorted(dev, rows)
        check(np.array_equal(dev[ix], rows), 'panel join')
        for role, arr in zip(('real','seen','held'), ix, strict=True):
            out[f'{n}-{role}'] = arr + len(splits['calibration'])
    check(list(out)==CFG['signal_groups'], 'group contract')
    return out


def chunks(cell, splits, fields):
    """Only open arrays requested by this phase. Verify global row IDs for every piece."""
    tag = label(cell)
    path = RUN/'models'/tag
    proof = read(RUN/'admission12.json')
    check(proof['commit']==RUN.name and proof['status']=='pass' and len(proof['receipts'])==12,'matrix')
    obj = sealed(path/'complete.json', proof['receipts'][tag])
    check(obj['commit']==RUN.name and obj['tag']==tag and obj['conditions']==list(CONDITIONS)
          and obj['unchanged'] and obj['layers']==list(LAYERS) and obj['dose']==list(DOSE),'model seal')
    parts = {k:[] for k in ('rows',*fields)}
    for file in obj['files']:
        f = path/file['name']
        sha(f,file['sha256'])
        with np.load(f,allow_pickle=False) as z:
            for key,vals in parts.items():
                values = z[key]
                check(len(values)==file['n'] and np.isfinite(values).all(),key)
                vals.append(values)
    data = {k:np.concatenate(v) for k,v in parts.items()}
    indices(data['rows'], np.r_[splits['calibration'],splits['development_test']], tag)
    return data
