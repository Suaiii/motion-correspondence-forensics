"""B-only development contract and input gates; paths refer to one private Git snapshot."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import sys


SOURCE = Path(__file__).resolve().parent
RUN = SOURCE.parent
if SOURCE.name != 'src':
    sys.path.extend([str(RUN/'optimization_b'), str(RUN)])

from readout import HELPER, read_json, require, sha


SEEDS = (211, 223, 227)
ARMS = ('i1d1', 'i1d0')
CONDITIONS = {'D': ('D', False), 'hard': ('hard', False), 'hard+G': ('hard', True)}
CELLS = ['-'.join(map(str, parts)) for parts in product(SEEDS, 'HW', ARMS, CONDITIONS)]
PAIRS = (('hard+G', 'D'), ('hard+G', 'hard'), ('hard', 'D'))


def disk():
    available = shutil.disk_usage(RUN).free
    require(available >= 47244640256, f'Capacity stop; notify user: {available}')
    return available


def context():
    disk()
    manifest = read_json(SOURCE/'manifest.json')
    cfg = read_json(SOURCE/'config.json')
    shared = read_json(SOURCE/'ROUND_TRANSFER_20261215.json')
    prior = shared['read_only']
    require(SOURCE.name == 'src' and Path.cwd() == Path(shared['project']) and RUN.name == manifest['commit']
            and RUN == Path.cwd()/cfg['run']/RUN.name and manifest['base'] == cfg['base'], 'Snapshot location')
    require(cfg['seeds'] == list(SEEDS) and cfg['arms'] == list(ARMS) and cfg['directions'] == {'H':'W', 'W':'H'}
            and cfg['conditions'] == {label:list(value) for label, value in CONDITIONS.items()}
            and cfg['weights'] == {'ranking':.25, 'G':.25, 'margin':0} and cfg['probe_all'] is True
            and cfg['calibration'] == 400 and cfg['strict_greater_ranks'] == [21, 5] and cfg['panels'] == [989, 993]
            and not cfg['independent_evaluation'] and cfg['minimum_available_bytes'] == 47244640256, 'Contract')
    for name, digest in manifest['hashes'].items():
        require(sha(SOURCE/name) == digest, name)
    require(sha(SOURCE/'PLAN.md') == cfg['plan_sha256'] and sha(SOURCE/'ROUND_TRANSFER_20261215.json') ==
            cfg['transfer_sha256'] and HELPER == Path(prior['helper']) and sha(HELPER) == prior['helper_sha256'],
            'Plan or shared protocol changed')
    stamp = dict(commit=RUN.name, config_sha256=sha(SOURCE/'config.json'), manifest_sha256=sha(SOURCE/'manifest.json'))
    return cfg, prior, stamp


def load_data(cfg, prior):
    from b9_common import dataset
    base, recipe, frozen, indices, layouts, cal, dev = dataset(prior)
    require(all(base[key] == value for key, value in cfg['training'].items()) and recipe['scale'] == 2
            and recipe['lr'] == .0001 and recipe['epochs'] == 10 and base['restart_step'] == cfg['restart_step'] == 4
            and base['checkpoint_every'] == cfg['checkpoint_every'] == 100
            and base['backends'] == {'i1d1':'triton', 'i1d0':'torch'}, 'B4 recipe')
    return base, recipe, frozen, indices, layouts, cal, dev


def schedule_for(base, recipe, rows, seed, source):
    from b4_protocol import schedule
    batches, _, lrs, plan = schedule(base, recipe, rows, seed, source)
    require(len(batches) == 612 and Counter(map(len, batches)) == {64:580, 45:32}
            and sum(map(len, batches)) == 38560 and sorted(plan['visits_by_role'].values()) == [19280, 19280],
            'Training budget')
    return batches, lrs, dict(order=plan['order_sha256'], lr=plan['lr_sha256'], boundaries=plan['lr_boundaries'])


def preflight(cfg, prior, stamp):
    import numpy as np
    import torch
    from b9_common import validate_prior
    from b10_selection import digest, schedule
    manifest = read_json(SOURCE/'manifest.json')
    base, recipe, frozen, indices, layouts, cal, dev = load_data(cfg, prior)
    require(manifest['trainer'] == base['trainer'], 'Original trainer')
    for name in manifest['frozen']:
        path = Path(prior['input_run'])/'frozen-trainer'/(name+'.py')
        require(sha(path) == manifest['hashes'][path.name], 'Frozen trainer changed: ' + name)
    proof = validate_prior(RUN, prior, {'B4_receipt':prior['b4_receipt_sha256'], 'endpoints':{}},
                           frozen, indices, cal, dev)
    require(proof['rows'] == [1197, 400, 2979] and set(layouts['989'].ravel()) < set(dev), 'Input counts')
    rows = frozen['rows']
    views = read_json(Path(prior['input_run'])/'views.json')['rows']
    require(len(views) == 4576 and all(rows[item['row']]['ancestor_id'] == item['ancestor_id'] for item in views),
            'Source identity')
    axes = dict(cal=cal, dev=dev, **layouts)
    schedules = {}
    for seed, source in product(SEEDS, 'HW'):
        batches, _, plan = schedule_for(base, recipe, rows, seed, source)
        other = schedule(dict(enumerate(rows)), base, recipe, seed, source)
        require(plan['order'] == other['order'] and plan['lr'] == other['lr']
                and plan['boundaries'] == other['boundaries'] and Counter(torch.cat(batches).tolist()) == other['visits']
                and Counter(other['real'].values()) == {48:271, 49:128}, 'Independent schedule')
        schedules[f'{seed}-{source}'] = plan
    require(not torch.cuda.is_initialized(), 'CPU preflight touched CUDA')
    return dict(**stamp, source_rows=proof['rows'], cross_split_overlap=proof['overlap'], schedules=schedules,
                axes={name:digest(value) for name, value in axes.items()}, trainer=manifest['trainer'],
                helper=prior['helper_sha256'], dense=prior['dense_sha256'], b4=prior['b4_receipt_sha256'],
                views=sha(Path(prior['input_run'])/'views.json'), recipe=base['train_config_sha256'],
                roles=base['role_order'], indices=prior['source_index'], numpy=np.__version__, torch=str(torch.__version__))


def digest_stream(tensors):
    return sha256(b''.join(item.detach().cpu().numpy().tobytes() for item in tensors)).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
