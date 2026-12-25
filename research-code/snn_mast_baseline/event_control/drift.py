"""Post-hoc CRF32 check: sealed media, clip-wise score movement and operating point."""
from hashlib import sha256
import sys

import numpy as np
import torch

from material import DATA, ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import HELD, REAL, MODELS, HEADS, SEEDS, SOURCES, subsets, endpoint, load_refs, take
from rates import cutoffs, evaluate


VIEWS = ('clean', 'crf32')
DEST = ROOT/'control/drift'


def paired_rows(rows, ids):
    pack = torch.load(DATA/'crf32.pt', weights_only=True, map_location='cpu', mmap=True)
    transformed = {v['sample_id']: v for v in pack['rows']}
    check(len(ids) == len(transformed) == len(pack['rows']) and set(ids) == set(transformed), 'ID set')
    labels = np.array([name(rows[i]) for i in ids])
    a, b = [np.array([x[i]['mean_motion'] for i in ids]) for x in (rows, transformed)]
    check(np.isfinite(a+b).all() and np.minimum(a,b).min() >= 0, 'motion metadata')
    return transformed, labels, a, b


def audit(rows, ids, hashes):
    transformed, labels, a, b = paired_rows(rows, ids)
    folder = DATA/'render32'
    release = read(folder/'all.json')
    check(release['verified'] and release['completed'] == len(ids), 'render release')
    args = sha256(' '.join(release['args']).encode()).hexdigest()
    size = 0
    frames = 0
    for i in ids:
        x, y = rows[i], transformed[i]
        p = folder/'clips'/sha256(i.encode()).hexdigest()
        marker = read(p.with_suffix('.json'))
        film = p.with_suffix('.mp4')
        check(marker['sample_id'] == i and marker['original'] == x['expected_sha256'] and
              marker['pts'] == x['native_pts'] == y['render']['rendered_pts'] and
              marker['sha256'] == sha(film) == y['render']['rendered_sha256'] and
              marker['command_sha256'] == args and marker['bytes'] == film.stat().st_size,
              'changed processing or media')
        size += marker['bytes']
        frames += marker['n']
    check((size, frames) == (release['bytes'], release['frames']), 'byte/frame total')
    movement = {}
    for g in SOURCES:
        ix = labels == g
        movement[g] = dict(n=int(ix.sum()), median_clean=float(np.median(a[ix])),
                           median_crf32=float(np.median(b[ix])), down=int(sum(b[ix]<a[ix])),
                           equal=int(sum(b[ix]==a[ix])))
    pin(DEST/'media.json', dict(verified=True, commit=snapshot()['commit'], views=hashes,
        n=len(ids), bytes=size, frames=frames, render=sha(folder/'all.json'), motion=movement))
    print(len(ids), size, frames, movement[REAL], movement['pika'])


def describe(obs, cal, ids, labels, motion_down):
    a, b = [take(obs[v], ids) for v in VIEWS]
    c = take(obs['clean'], cal)
    scale = c.std()
    check(scale > 0 and np.isfinite(a+b).all(), 'score scale')
    threshold = cutoffs(c)[0]
    groups = {}
    for g in SOURCES:
        ix = labels == g
        x, y = a[ix], b[ix]
        delta = (y-x)/scale
        result = dict(n=len(x), down=int(sum(y<x)), up=int(sum(y>x)), median=float(np.median(delta)),
            motion_and_score_down=int(sum((y<x)&motion_down[ix])), motion_down=int(sum(motion_down[ix])),
            clean=int(sum(x>threshold)), crf32=int(sum(y>threshold)))
        if g == REAL:
            check(len(x) == 2000, 'true negative count')
            t0, tp = [float((np.sort(z)[-100]-threshold)/scale) for z in (x,y)]
            result.update(clean_q95_margin=t0, crf_q95_margin=tp, q95_shift=tp-t0)
        groups[g] = result
    return groups


def scores(rows, sets, refs, hashes):
    ids = sets['crf32']
    _, labels, a, b = paired_rows(rows, ids)
    sign = b<a
    checkpoint = ROOT/'control/full'
    receipt = read(checkpoint/'receipt.json')
    check(receipt['checked'] and sha(checkpoint/'cells.json') == receipt['files']['cells'], 'full review')
    prior = read(checkpoint/'cells.json')
    media = read(DEST/'media.json')
    check(media['verified'] and media['views'] == hashes, 'media audit')
    # Replay the pre-existing single-variable probe; never choose its direction
    # or a threshold using processed videos.
    original_probe = read(ROOT/'control/shortcut.json')['results']['mean_motion']
    cut = cutoffs([-rows[i]['mean_motion'] for i in sets['calibration']])
    check(original_probe['direction'] == -1 and original_probe['cuts'] == cut.tolist(), 'motion rule')
    movement_probe = {k:evaluate(-z,labels,cut) for k,z in zip(VIEWS,(a,b))}
    for g in (*HELD, REAL, 'pika'):
        check(movement_probe['clean']['source'][g]['hits'] == original_probe['source'][g]['hits'],
              'motion replay')
    table, summary = {}, {}
    for arm in (*HEADS, *MODELS):
        samples = []
        for seed in ([None] if arm in HEADS else SEEDS):
            key = arm if seed is None else f'{seed}/{arm}'
            x = ({v: refs[v][arm] for v in VIEWS} if seed is None else
                 endpoint(seed,arm,VIEWS,hashes,sets)[0])
            results = describe(x,sets['calibration'],ids,labels,sign)
            table[key] = results
            samples.append(results)
            for g, item in results.items():
                check(item['motion_down'] == media['motion'][g]['down'], 'motion')
                if seed is not None:
                    check(item['clean'] == prior[key]['clean_crf32']['raw']['source'][g]['hits'] and
                          item['crf32'] == prior[key]['crf32']['raw']['source'][g]['hits'], 'score counts')
        summary[arm] = {}
        for group, names in [('real',[REAL]), ('pika',['pika']), ('held',HELD)]:
            cells = [x[g] for x in samples for g in names]
            avg = {}
            for k in ('down','up','motion_down','motion_and_score_down'):
                avg[k] = float(np.mean([z[k]/z['n'] for z in cells]))
            for k in ('median','clean_q95_margin','crf_q95_margin','q95_shift'):
                if k in cells[0]:
                    avg[k] = float(np.mean([z[k] for z in cells]))
            summary[arm][group] = avg
        print(arm, summary[arm]['real']['q95_shift'], summary[arm]['held']['down'])
    pin(DEST/'cells.json',table)
    pin(DEST/'summary.json',summary)
    pin(DEST/'receipt.json',dict(verified=True,commit=snapshot()['commit'],views=hashes,
        media=sha(DEST/'media.json'), summary=sha(DEST/'summary.json'), cells=sha(DEST/'cells.json'),
        source=sha(checkpoint/'receipt.json'), models=len(table),
        probe=sha(ROOT/'control/shortcut.json'), movement_probe=movement_probe,
        rule='Delta and 100th-highest real margin in clean calibration SD. Average per source and seed.'))


if __name__ == '__main__':
    torch.set_num_threads(2)
    free(ROOT)
    DEST.mkdir(exist_ok=True)
    data_rows, data = load_material()
    panels = subsets(data_rows)
    reference, seals = load_refs(data_rows, data, panels, VIEWS)
    stage = sys.argv[1]
    if stage == 'drift_media':
        audit(data_rows, panels['crf32'], seals)
    else:
        check(stage == 'drift', 'stage')
        scores(data_rows, panels, reference, seals)
