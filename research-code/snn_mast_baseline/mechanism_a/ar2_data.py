"""Bind A-R2 to immutable B4 D models and the A-R1 feature cache."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from core import PROJECT, ROOT, ROLES, atomic, read, report, require, sha

DOC = Path('research/records/2026-12-04-snn-propagation')
RUN = ROOT/'mech_a/ar2_transfer_codec_v1'
CODE = Path(__file__).resolve().parent
ARMS = ('i1d1', 'i1d0')
SOURCES = ('H', 'W')
VIEWS = ('original', 'crf23', 'crf32')
FIELDS = ('order', 'view_order', 'lr', 'short_sha256', 'backend')


def i64_digest(values):
    return sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def cells(contract):
    return product(contract['seeds'], SOURCES, ARMS)


def label(cell):
    return '-'.join(map(str, (*cell, 'D')))


def context():
    records = CODE.parents[2]/DOC/'mechanism-a'
    path = records/'AR2_CONFIG_20261215.json'
    contract_path = records/'AR2_CONTRACT_20261215.json'
    config = read(path)
    require(sha(contract_path) == config['contract_sha256'], 'A-R2 contract digest')
    contract = read(contract_path)
    require(PROJECT/contract['AR2']['output_run'] == RUN and
            tuple(contract['arms']) == ARMS and tuple(contract['training_direction']) == SOURCES
            and tuple(contract['AR2']['views']) == VIEWS, 'Run layout identity')
    return config, contract, dict(commit=(RUN/'commit.txt').read_text().strip(), config_sha256=sha(path))


def headroom(config):
    free = shutil.disk_usage(RUN).free
    require(free >= config['minimum_free_bytes'], f'Disk headroom exhausted ({free} bytes). Stop and report.')
    return free


def archive(contract):
    inputs = contract['read_only']
    prior = PROJECT/inputs['input_run']
    path = PROJECT/inputs['b4_archive']
    config = prior/DOC/'optimization-b/B4_CONFIG.json'
    require(sha(path) == inputs['b4_receipt_sha256'] and sha(config) == inputs['b4_config_sha256'],
            'B4 receipt or configuration digest')
    b4, receipt = read(config), read(path)
    require(receipt['run'] == inputs['input_run'] and receipt['config_sha256'] == sha(config)
            and receipt['panel'] == inputs['source_index'] and receipt['seeds'] == contract['seeds'],
            'B4 archive identity')
    dependencies = prior/'dependencies.sha256'
    require(sha(dependencies) == receipt['cloud_sha256']['dependencies.sha256'], 'B4 dependency manifest')
    trainer = prior/'frozen-trainer'
    entries = {}
    for line in dependencies.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        artifact = Path(name)
        if artifact.parent.name == 'frozen-trainer':
            filename = artifact.name
            require(filename not in entries or entries[filename] == digest, 'Conflicting B4 trainer digest')
            entries[filename] = digest
    needed = ('p08_learning.py','train_temporal.py','model.py','fast_multispike.py',
              'evaluate.py','p08_followup.py','run.py')
    require(set(needed) <= entries.keys(), 'Frozen scoring dependency coverage')
    for name in needed:
        require(sha(trainer/name) == entries[name], f'Frozen scoring source changed: {name}')
    recipe = trainer/'OVERNIGHT_TRAIN_CONFIG_20261213.json'
    require(sha(recipe) == b4['train_config_sha256'], 'Frozen B4 recipe hash')
    return prior, b4, receipt, read(recipe)


def endpoint(contract, prior, receipt, cell):
    seed, source, arm = cell
    name = label(cell)
    folder = prior/'models'/name
    meta = receipt['models'][name]
    completion = folder/'complete.json'
    require(sha(completion) == meta['receipt_sha256'], f'B4 completion seal {name}')
    original = read(completion)
    require(all(meta[k] == v for k,v in original.items()) and
            (meta['seed'],meta['direction'],meta['arm'],meta['regime']) == (seed,source,arm,'D') and
            meta['backend'] == ('triton' if arm == 'i1d1' else 'torch') and
            meta['steps'] == contract['step'] and meta['visits'] == contract['visits'] and
            meta['short_visits'] == 0 and meta['view_order'] == 'original-only', f'B4 D endpoint {name}')
    require(sha(folder/'latest.pt') == meta['checkpoint_sha256']
            and sha(folder/'scores.npz') == meta['scores_sha256'], f'B4 D data seal {name}')
    return folder, meta


def load_panels(contract, rows):
    frozen = contract['read_only']
    folder = PROJECT/frozen['panel_path']
    panels = {}
    for size, spec in frozen['source_index'].items():
        path = folder/spec['file']
        require(sha(path) == spec['sha256'], f'Panel file {size}')
        ids = np.load(path, allow_pickle=False)
        require(ids.dtype == np.int64 and ids.shape == (spec['rows'],)
                and np.all(np.diff(ids)>0) and i64_digest(ids) == spec['le_i64'], f'Panel order {size}')
        groups = defaultdict(dict)
        for idx in ids.tolist():
            row = rows[idx]
            role = row['archive_role']
            require(row['split'] == 'development_test' and role in ROLES
                    and row['label'] == int(role != 'real'), 'Development row identity')
            group = groups[row['ancestor_id']]
            require(role not in group, 'Duplicate role in development triplet')
            group[role] = idx
        require(len(groups) == int(size) and all(set(g) == set(ROLES) for g in groups.values()),
                f'Development coverage {size}')
        panels[size] = (ids, dict(sorted(groups.items())))
    require(set(panels['989'][0]).issubset(panels['993'][0]), 'Panels are not nested')
    return panels


def archive_scores(path, cal, dev, meta):
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(z['cal_indices'],cal) and np.array_equal(z['dev_indices'],dev), 'B4 batch context')
        scores = z['calibration'], z['original']
    require(all(v.dtype == np.float32 and np.isfinite(v).all() and v.shape == ids.shape
                for v,ids in zip(scores,(cal,dev))), 'B4 archived score layout')
    require([float(np.sort(scores[0])[-r]) for r in (21,5)] == meta['cutoffs'], 'B4 archived cutoffs')
    return scores


def prepare():
    import torch

    start = perf_counter()
    config, contract, key = context()
    free = headroom(config)
    frozen = contract['read_only']
    prior, _, receipt, _ = archive(contract)
    dense = PROJECT/frozen['dense']
    require(sha(dense) == frozen['dense_sha256'] and sha(PROJECT/frozen['helper']) == frozen['helper_sha256'],
            'Dense cache or shared tool hash')
    cache = torch.load(dense, weights_only=True, map_location='cpu', mmap=True)
    rows = cache['rows']
    panels = load_panels(contract, rows)
    dev, groups = panels['993']
    residual = cache['residual'].numpy()
    require(residual.shape == (4597,8,7,14,14) and residual.dtype == np.float32 and
            cache['source']['exact_grid'], 'Frozen dense feature layout')
    cal = np.array([i for i,row in enumerate(rows) if row['split'] == 'calibration'],dtype=np.int64)
    require(len(cal) == 400 and all(rows[i]['archive_role'] == 'real' and rows[i]['label'] == 0 for i in cal),
            'Real calibration set')
    splits = (cal,dev,[i for i,r in enumerate(rows) if r['split'] == 'train'])
    for key_name in ('ancestor_id','expected_sha256','sample_id'):
        per_split = [{rows[i][key_name] for i in ids} for ids in splits]
        require(sum(map(len,per_split)) == len(set.union(*per_split)), f'Split crossover: {key_name}')
    model_digests = []
    for cell in cells(contract):
        folder, meta = endpoint(contract,prior,receipt,cell)
        archive_scores(folder/'scores.npz',cal,dev,meta)
        model_digests.append(meta['checkpoint_sha256'])
    model_digest = sha256(''.join(model_digests).encode()).hexdigest()
    require(model_digest == frozen['weights_sha256_of_concatenated_hex'], 'Ordered B4 weights changed')
    spec = contract['AR2']
    features = PROJECT/spec['input_features']
    files = sorted(features.glob('*.npz'), key=lambda p:int(p.stem))
    expected = {str(min(g.values())):sorted(g.values()) for g in groups.values()}
    require(len(files) == len(expected) == 993 and {f.stem for f in files} == expected.keys(),
            'A-R1 feature shard coverage')
    packed = np.empty((3,len(dev),*residual.shape[1:]), dtype=np.float32)
    digests = []
    for path in files:
        meta = read(path.with_suffix('.json'))
        digest = sha(path)
        require(meta['config_sha256'] == spec['config_sha256'] and meta['artifact_sha256'] == digest
                and meta['cache_max_difference'] == 0., f'A-R1 shard seal {path.stem}')
        with np.load(path, allow_pickle=False) as z:
            ids, data = z['indices'],z['residual']
            require(ids.tolist() == expected[path.stem] and data.shape == (3,3,8,7,14,14) and
                    data.dtype == np.float32 and np.isfinite(data).all() and
                    np.array_equal(data[0],residual[ids]), f'A-R1 shard view or row identity {path.stem}')
            packed[:,np.searchsorted(dev,ids)] = data
        digests.append(digest)
    digest = sha256(''.join(digests).encode()).hexdigest()
    require(digest == spec['features_sha256_of_concatenated_hex_ascending_numeric_stem'], 'Ordered A-R1 features changed')
    payload = RUN/'paired.npy'
    atomic(payload, lambda stream: np.save(stream, packed, allow_pickle=False))
    layouts = {size:np.searchsorted(dev,[[g[r] for g in triplets.values()] for r in ROLES]).tolist()
               for size,(_,triplets) in panels.items()}
    report(RUN/'inputs.json', dict(**key, features_sha256=digest, ordered_weights_sha256=model_digest,
           paired_sha256=sha(payload), cal=cal.tolist(), dev=dev.tolist(), layout=layouts,
           views=VIEWS, endpoint_count=len(model_digests), groups=len(files),free_bytes=free,
           cpu_and_io_seconds=perf_counter()-start))


def admitted(key):
    manifest = read(RUN/'inputs.json')
    require(all(manifest[k] == key[k] for k in ('commit','config_sha256')) and
            tuple(manifest['views']) == VIEWS and manifest['groups'] == 993 and
            manifest['endpoint_count'] == 56, 'Input admission identity')
    return manifest


if __name__ == '__main__':
    prepare()
