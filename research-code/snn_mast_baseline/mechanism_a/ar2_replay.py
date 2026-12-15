"""Score each frozen B4 model with its original calibration and full dev context."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from ar2_data import ARMS, FIELDS, RUN, SOURCES, VIEWS, admitted, archive, archive_scores, cells, context, endpoint, headroom, label
from core import PROJECT, atomic, read, report, require, sha


def replay(cell):
    import torch

    started = perf_counter()
    config, contract, key = context()
    manifest = admitted(key)
    free = headroom(config)
    require(cell in set(cells(contract)), 'Unregistered model')
    require(torch.__version__ == '2.8.0+cu128', 'B4 replay runtime')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    prior, b4, receipt, recipe = archive(contract)
    import p08_learning
    import train_temporal

    require(all(Path(m.__file__).parent.resolve() == (prior/'frozen-trainer').resolve()
                for m in (p08_learning,train_temporal)), 'B4 source import mismatch')
    folder, meta = endpoint(contract,prior,receipt,cell)
    name = label(cell)
    seed, source, arm = cell
    cal, dev = (np.asarray(manifest[k],dtype=np.int64) for k in ('cal','dev'))
    archive_cal, archive_dev = archive_scores(folder/'scores.npz',cal,dev,meta)
    state = torch.load(folder/'latest.pt', weights_only=True,map_location='cpu')
    identity = dict(commit=meta['commit'],config_sha256=meta['config_sha256'],seed=seed,
                    direction=source,arm=arm,regime='D',**{k:meta[k] for k in FIELDS})
    require(state['identity'] == identity and state['step'] == contract['step']
            and state['visits'] == contract['visits'], 'Checkpoint state identity')
    dense = torch.load(PROJECT/contract['read_only']['dense'],map_location='cpu',weights_only=True,mmap=True)
    torch.manual_seed(seed)
    model = train_temporal.make_scoring_model(arm,dense,recipe['scale'],
                                             atan_backward=b4['backends'][arm]).cuda()
    model.load_state_dict(state['model'])
    model.eval()
    del state
    payload = RUN/'paired.npy'
    require(sha(payload) == manifest['paired_sha256'], 'Prepared view digest')
    packed = np.load(payload,mmap_mode='c',allow_pickle=False)
    require(packed.shape == (3,len(dev),8,7,14,14), 'Prepared view shape')
    service = perf_counter()
    cal_tensor = torch.as_tensor(cal)
    dev_tensor = torch.as_tensor(dev)
    clean_cal = p08_learning.score(arm,model,dense['residual'],cal_tensor)[0].numpy()
    clean_dev = p08_learning.score(arm,model,dense['residual'],dev_tensor)[0].numpy()
    bound = contract['replay_logit_max_abs_diff']
    differences = {}
    for tag, value, expected in (('calibration',clean_cal,archive_cal),('dev',clean_dev,archive_dev)):
        gap = float(np.abs(value-expected).max())
        flips = [int(np.count_nonzero((value>cut)!=(expected>cut))) for cut in meta['cutoffs']]
        require(gap <= bound and not any(flips), f'B4 {tag} replay differs: {name}, {gap}, {flips}')
        differences[tag] = dict(max_abs_delta=gap,flips=flips)
    cut_gap = np.abs(np.sort(clean_cal)[[-21,-5]]-meta['cutoffs'])
    require((cut_gap <= bound).all(), 'Replay calibration ranks differ')
    # Local indexing preserves the archived global row order and each batch of eight.
    local = torch.arange(len(dev))
    changed = [p08_learning.score(arm,model,torch.from_numpy(packed[v]),local)[0].numpy()
               for v in (1,2)]
    seconds = perf_counter()-service
    artifact = RUN/'models'/f'{name}.npz'
    atomic(artifact,lambda stream:np.savez_compressed(stream,dev_indices=dev,cal_indices=cal,
                            calibration=archive_cal,scores=np.stack((clean_dev,*changed))))
    report(artifact.with_suffix('.json'),dict(**key, cell=name, views=VIEWS, rows=len(dev),calibration=len(cal),
        paired_sha256=manifest['paired_sha256'],artifact_sha256=sha(artifact),
        weight_sha256=meta['checkpoint_sha256'], b4_scores_sha256=meta['scores_sha256'],
        cutoffs=meta['cutoffs'],cutoff_replay_max_delta=float(cut_gap.max()),replay=differences,
        score_service_seconds=seconds,setup_and_io_seconds=perf_counter()-started-seconds,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),free_bytes=free))


def sealed(cell, key, manifest):
    name = label(cell)
    path = RUN/'models'/f'{name}.npz'
    item = read(path.with_suffix('.json'))
    require(all(item[k] == key[k] for k in key) and item['cell'] == name and tuple(item['views']) == VIEWS
            and item['paired_sha256'] == manifest['paired_sha256'] and item['artifact_sha256'] == sha(path)
            and item['rows'] == len(manifest['dev']) and item['calibration'] == 400
            and set(item['replay']) == {'calibration','dev'}
            and all(v['max_abs_delta'] <= 1e-5 and v['flips'] == [0,0] for v in item['replay'].values()),
            f'Replay seal mismatch: {name}')
    with np.load(path, allow_pickle=False) as z:
        require(z['dev_indices'].tolist() == manifest['dev'] and z['cal_indices'].tolist() == manifest['cal'],
                'Scored rows changed')
        scores, cal = z['scores'],z['calibration']
    require(scores.shape == (3,len(manifest['dev'])) and scores.dtype == np.float32 and
            cal.shape == (400,) and np.isfinite(scores).all() and
            np.isfinite(cal).all() and np.sort(cal)[[-21,-5]].tolist() == item['cutoffs'], 'Sealed score values')
    return scores,cal,item


def pilot():
    config, contract, key = context()
    manifest = admitted(key)
    first = {label(cell):sealed(cell,key,manifest)[2] for cell in cells(contract) if cell[0] == contract['replay_seed']}
    require(len(first) == 4, 'Incomplete pilot')
    report(RUN/'pilot.json', dict(**key, checked=first, score_service_seconds=sum(x['score_service_seconds'] for x in first.values()),
                                  projected_remaining_score_seconds=13*sum(x['score_service_seconds'] for x in first.values()),
                                  free_bytes=headroom(config)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('seed',nargs='?',type=int)
    parser.add_argument('source',nargs='?',choices=SOURCES)
    parser.add_argument('arm',nargs='?',choices=ARMS)
    args = parser.parse_args()
    if args.pilot:
        pilot()
    else:
        replay((args.seed,args.source,args.arm))
