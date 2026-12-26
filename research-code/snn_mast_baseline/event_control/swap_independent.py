"""CPU-only independent reconstruction from v2 NPZ predictions and upstream cache rows.

Usage: python -B swap_independent.py UPSTREAM SWAP
The output contains aggregates only. Nothing here imports the main evaluator.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch


GROUPS = ('Crafter','Gen2','HotShot','Lavie','ModelScope','MoonValley','MorphStudio','Show_1','Sora')
REAL = 'kinetics400'
SEEDS = (17,29,43)
ARMS = ('OD','SD','SF')
KEYS = ('00','10','01','11')
DRAWS = 4000
RNG_SEED = 2026122601
EDGE = 0.008383216429501772
MODEL_COMMIT = '2138ca16d9c0af1658504ec868ae65cb9b5a00b2'
FULL = '8e45297c79f4d511379c99097365a1f58575c14e8ae55b2b83170d397bdab0b2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source(row):
    return row['generator'] if row['label'] == 1 else row['real_source']


def cohort(parent):
    manifest = parent / 'control/full/receipt.json'
    require(sha(manifest) == FULL, 'upstream contract')
    seals = read(manifest)['views']
    views = {}
    for key in ('clean','crf32','scale320','scale480'):
        folder = parent / 'data'
        path = folder / (key+'.pt')
        marker = read(folder / (key+'.ready.json'))
        require(marker['verified'] and marker['sha256'] == seals[key] == sha(path), 'cache seal')
        rows = torch.load(path, map_location='cpu', mmap=True, weights_only=True)['rows']
        by_id = {row['sample_id']: row for row in rows}
        require(len(rows) == len(by_id) == marker['n'], 'duplicate or missing ID')
        require(all(row['condition'] == key for row in rows), 'condition')
        views[key] = by_id
    clean = views['clean']
    require(len(clean) == len({row['ancestor_id'] for row in clean.values()}) == 23557,
            'one clip per ancestor')
    cal = sorted(k for k,r in clean.items() if r['split'] == 'calibration')
    require(len(cal) == 1000 and all(source(clean[k]) == REAL and clean[k]['label'] == 0 for k in cal),
            'calibration')
    dev = {k for k,r in clean.items() if r['split'] == 'development_test'}
    train_motion = sorted(r['mean_motion'] for r in clean.values()
                          if r['split'] == 'train' and r['label'] == 0)
    require(len(train_motion) == 6000 and abs(.1 * train_motion[599] + .9 * train_motion[600] - EDGE) < 1e-14,
            'motion decile')
    require(views['scale320'].keys() == views['scale480'].keys() and len(views['scale320']) == 1208,
            'scale intersection')
    ids = sorted(dev.intersection(*views.values()), key=lambda i: clean[i]['ancestor_id'])
    require(len(ids) == 1207 and len(views['crf32']) == 10544 and len(dev) == 10557, 'panel size')
    counts = Counter(source(clean[k]) for k in ids)
    expected = {**{s:64 for s in GROUPS},'Sora':56,'WildScrape':63,'pika':64,REAL:512}
    require(counts == expected, 'panel composition')
    fields = ('ancestor_id','expected_sha256','native_pts','split','label','generator','real_source')
    for i in ids:
        row = clean[i]
        pts = [Fraction(t) for t in row['native_pts']]
        require(len(pts) == 8 and sorted(set(pts)) == pts and row['label'] == int(source(row) != REAL),
                'label or native frame identity')
        for view in views.values():
            require(all(view[i][field] == row[field] for field in fields), 'view row mismatch')
        render = views['crf32'][i]['render']
        require(render['rendered_pts'] == row['native_pts'] and len(render['rendered_sha256']) == 64,
                'render linkage')
    labels = np.array([source(clean[i]) for i in ids])
    masks = {s:labels == s for s in counts}
    low = np.array([clean[i]['mean_motion'] <= EDGE for i in ids])
    masks['low'] = masks[REAL] & low
    masks['other'] = masks[REAL] & ~low
    require(masks['low'].any() and masks['other'].any(), 'empty motion stratum')
    populations = {'clean':dev.union(cal), 'crf32':set(views['crf32'])}
    return ids, [clean[i]['ancestor_id'] for i in ids], cal, masks, seals, populations


def prediction(parent, root, seed, arm, frame, receipt):
    ids, ancestors, cal, masks, seals, populations = frame
    tag = f'{seed}-{arm}'
    folder = parent / 'train' / f'seed{seed}' / arm
    trained = read(folder / 'trained.json')
    require(trained['verified'] and trained['steps'] == 1880 and trained['visits'] == 120000 and
            sha(folder / trained['file']) == trained['sha256'], 'training seal')
    original = []
    for key in ('clean','crf32'):
        marks = read(folder / (key+'.ready.json'))
        path = folder / (key+'.npz')
        require(marks['verified'] and marks['sha256'] == sha(path) and marks['arm'] == arm and
                marks['seed'] == seed and marks['view'] == key and marks['commit'] == MODEL_COMMIT and
                marks['cache_sha256'] == seals[key] and marks['state_sha256'] == trained['state_sha256'] and
                marks['checkpoint_sha256'] == trained['sha256'], 'original endpoint seal')
        with np.load(path,allow_pickle=False) as z:
            vals = z['logit'].astype(np.float64)
            pred = dict(zip(z['sample_id'].tolist(),vals,strict=True))
        require(len(pred) == len(vals) and pred.keys() == populations[key] and np.isfinite(vals).all(),
                'original scores')
        if key == 'clean':
            c = sorted((pred[i] for i in cal), reverse=True)
            threshold = float(c[50])
            sigma = float(np.sqrt(np.mean(np.square(np.subtract(c,np.mean(c))))))
            require(sigma > 0, 'zero calibration variance')
        original.append([pred[i] for i in ids])
    path = root / 'predictions' / (tag+'.npz')
    meta = receipt['endpoints'][tag]
    require(sha(path) == meta['sha256'] and trained['sha256'] == meta['model']['checkpoint'],
            'frozen scores seal')
    with np.load(path,allow_pickle=False) as z:
        local = z['sample_id'].tolist()
        index = {k:j for j,k in enumerate(local)}
        require(len(local) == len(index) and set(ids) == set(local), 'hybrid scores population')
        order = [index[i] for i in ids]
        require(z['ancestor_id'][order].tolist() == ancestors, 'hybrid ancestors')
        scores = np.stack([z[k][order] for k in KEYS],axis=1).astype(np.float64)
    require(scores.shape == (1207,4) and np.isfinite(scores).all(), 'hybrid scores')
    baselines = np.array(original).T
    delta = float(np.max(np.abs(scores[:,[0,3]] - baselines)))
    require(delta < 1e-5 and np.array_equal(scores[:,[0,3]] > threshold,baselines > threshold),
            'replay mismatch')
    hit = scores > threshold
    margin = (scores - threshold) / sigma
    stats = {'threshold':threshold, 'sd':sigma, 'max_abs':delta,
             'tail':np.sort(margin[masks[REAL]],axis=0)[-26].tolist(), 'groups':{}}
    for key, keep in masks.items():
        good = hit[keep] == (key not in (REAL,'low','other'))
        before = good[:,0:1]
        n = int(keep.sum())
        pieces = {'added_error':before & ~good, 'corrected':~before & good,
                  'both_wrong':~before & ~good, 'both_correct':before & good}
        require(np.all(sum(m.sum(axis=0) for m in pieces.values()) == n),'transition counts')
        stats['groups'][key] = dict(n=n, hits=hit[keep].sum(axis=0).tolist(),
                                    margin=margin[keep].mean(axis=0).tolist(),
                                    **{k:m.sum(axis=0).tolist() for k,m in pieces.items()})
    return stats, np.stack((hit,margin),axis=-1)


def contrasts(x):
    a,b,c,d = np.moveaxis(x,-1,0)
    effects = dict(pixel=b-a, trajectory=c-a, interaction=(d-c)-(b-a), total=d-a,
                   pixel_after=d-c, trajectory_after=d-b, pixel_minus_trajectory=b-c)
    require(np.max(np.abs(effects['total'] - sum(effects[k] for k in ('pixel','trajectory','interaction'))))
            < 1e-12, 'contrast accounting')
    return {**dict(zip(KEYS,(a,b,c,d))), **effects}


def estimates(values,masks,n_draws=DRAWS):
    # Per-ancestor rows are already ordered lexicographically by ancestor_id.
    # The first row contains the exact sample, remaining rows independently redraw
    # each source with replacement, always keeping all models and combinations together.
    rng = np.random.default_rng(RNG_SEED)
    source_values = []
    for name in (REAL,*GROUPS):
        clips = values[masks[name]]
        n = len(clips)
        selection = rng.integers(n,size=(n_draws,n))
        result = np.empty((n_draws+1,*clips.shape[1:]),dtype=float)
        result[0] = clips.mean(axis=0)
        for start in range(0,n_draws,64):
            idx = selection[start:start+64]
            result[start+1:start+1+len(idx)] = clips[idx].mean(axis=1)
        source_values.append(result)
    held = np.mean(source_values[1:],axis=0)
    real = source_values[0]
    all_metrics = np.concatenate((held,real),axis=-1)
    picked = np.vstack((np.arange(len(SEEDS)),rng.integers(len(SEEDS),size=(n_draws,len(SEEDS)))))
    grouped = all_metrics[np.arange(n_draws+1)[:,None],picked].mean(axis=1)
    models = dict(zip(ARMS, np.moveaxis(grouped,1,0)))
    models['SD-OD'] = models['SD'] - models['OD']
    models['SD-SF'] = models['SD'] - models['SF']
    output = {}
    for key, matrix in models.items():
        output[key] = {}
        for k,name in enumerate(('recall','margin','fpr','real_margin')):
            table = {}
            for label, series in contrasts(matrix[:,:,k]).items():
                table[label] = [float(series[0]), *np.quantile(series[1:],[.025,.975]).tolist()]
            output[key][name] = table
    return output


def main(parent,root):
    require(shutil.disk_usage(root).free > (15 << 30), 'free disk floor')
    torch.set_num_threads(1)
    receipt_path = root / 'receipt.json'
    receipt = read(receipt_path)
    require(receipt['run']=='snn_swap_20261226_v2' and receipt['verified'] and not receipt['training'] and
            not receipt['refit'] and len(receipt['endpoints']) == 9, 'complete v2 results needed')
    frame = cohort(parent)
    masks = frame[3]
    points = {}
    values = np.empty((len(frame[0]),len(SEEDS),len(ARMS),len(KEYS),2),dtype=np.float64)
    for s,seed in enumerate(SEEDS):
        for a,arm in enumerate(ARMS):
            tag = f'{seed}-{arm}'
            points[tag], values[:,s,a] = prediction(parent,root,seed,arm,frame,receipt)
            print('checked', tag, flush=True)
    out = {'verified':True, 'code_sha256':sha(Path(__file__)), 'receipt_sha256':sha(receipt_path),
           'order':KEYS,'rng':RNG_SEED,'draws':DRAWS,'cells':points,'estimates':estimates(values,masks)}
    payload = (json.dumps(out,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    require(shutil.disk_usage(root).free > (15 << 30) + len(payload), 'free disk floor')
    path = root / 'independent.json'
    if not path.exists():
        with path.open('xb') as f:
            f.write(payload)
    require(path.read_bytes() == payload,'previous output differs')
    print('independent verified',sha(path))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
