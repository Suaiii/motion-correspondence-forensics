"""CPU admission. Rejoin A-R6 shards and B4 D by explicit IDs, no new scores."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import torch
from ar5_evidence import inventory
from ar6_audit import roster
from ar7_core import (A, B4, C, CELLS, CODE, JOINT, PREV, R6, RECORD, REFERENCE, RUN, SEEDS,
                      SHARED, SPLITS, archive, check, check_run, cuts, digest, free, indices, label,
                      negative, panel, read, report, sealed, sha, view_index)


def history(cell, splits, record):
    tag = label(cell)
    path = PREV/'models'/tag
    seal = R6['models'][tag]
    info = sealed(path/'complete.json',seal['seal'])
    check(info['tag']==tag and info['commit']==PREV.name and info['unchanged'] and info['status']=='pass'
          and info['archive_sha256']==record['scores_sha256'] and info['checkpoint_sha256']==record['checkpoint_sha256']
          and info['conditions']==R6['conditions'] and info['conditions'][0]=='T0', 'A-R6 model identity')
    archived = archive(cell,'D',splits)
    for (part,ids),ref in zip((('cal',splits['calibration']),('dev',splits['development_test'])),archived,strict=True):
        rows,values = [],[]
        for item in info['files']:
            if item['split'] != part:
                continue
            file = path/item['name']
            sha(file,item['sha256'])
            with np.load(file,allow_pickle=False) as data:
                rows.append(data['rows'])
                values.append(data['logits'][:,0])
                check(len(rows[-1])==item['n'] and np.isfinite(data['logits']).all(), 'R6 scores')
        indices(np.concatenate(rows),ids,'R6 '+part)
        check(np.array_equal(ref,np.concatenate(values)), 'A-R6 T0 archived scores')
    return len(info['files']),cuts(archived[0])


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    meta = check_run()
    prior = sealed(PREV/'export/receipt.json',A['receipt_sha256'])
    exit_info = read(PREV/'exit.json')
    check(prior==R6 and exit_info['receipt_sha256']==A['receipt_sha256'] and
          exit_info['exit_code']==prior['exit_code']==0 and prior['status']=='complete' and
          prior['manifest']['commit']==PREV.name and prior['manifest']['release']==C['previous_release'], 'A-R6 receipt')
    admitted = sealed(PREV/'admission12.json',prior['admissions']['admission12'])
    check(admitted['receipts']=={tag:v['seal'] for tag,v in prior['models'].items()},'previous admissions')
    shared = prior['inputs']['inputs']
    anchor = sealed(Path(SHARED['b4_archive']),SHARED['b4_receipt_sha256'])
    cfg = sealed(B4/RECORD/'optimization-b/B4_CONFIG.json',SHARED['b4_config_sha256'])
    check(cfg['train_config_sha256']==shared['training_config_sha256'] and
          cfg['qualification_sha256']==shared['qualification_sha256'] and shared['indices']==SHARED['source_index']
          and shared['cache_sha256']==SHARED['dense_sha256'],'B4 source contracts')
    sha(B4/'frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json',cfg['train_config_sha256'])
    for name in ('views.json','dependencies.sha256'):
        sha(B4/name,anchor['cloud_sha256'][name])
    deps = (B4/'dependencies.sha256').read_text().splitlines()
    check(len(deps)==144,'B4 dependencies')
    for line in deps:
        h,name = line.split(maxsplit=1)
        sha(Path(name.lstrip('*')),h)
    script = CODE/JOINT/'ar5-b9/check_cloud.py'
    b4 = json.loads(subprocess.check_output([sys.executable,'-B',script],text=True))
    check(b4==read(script.with_name('CLOUD_CHECK.json'))==prior['inputs']['b4'],'72 B4 points')
    views,parts,panels,overlap = inventory(shared,B4,SHARED)
    rows,splits = view_index()
    check(rows==views,'view map')
    for k in SPLITS:
        indices(splits[k],parts[k],k)
    for n in (989,993):
        indices(np.sort(panel(n,rows).ravel()),panels[n],'panel '+str(n))
    data = torch.load(SHARED['dense'],map_location='cpu',mmap=True,weights_only=True)
    check(data['residual'].dtype==torch.float32,'dense FP32')
    for idx in np.array_split(np.r_[splits['calibration'],splits['development_test']],32):
        check(torch.isfinite(data['residual'][idx]).all(),'nonfinite input')
    schedules,models = {},{}
    for seed in SEEDS:
        for d in ('H','W'):
            order,real = roster(data['rows'],seed,d)
            check(set(real)=={i for i in splits['train'] if views[i]['role']=='real'},'training real IDs')
            schedules[f'{seed}-{d}'] = dict(order=order,real_visits_sha256=digest(np.asarray(real,'<i8').tobytes()),
                                              unique_real=len(set(real)),unique_fake=399)
    check(schedules==prior['inputs']['training'],'two training directions')
    for cell in CELLS:
        seed,d,arm = cell
        tag = label(cell)+'-D'
        ref = REFERENCE['endpoints'][tag]
        folder = B4/'models'/tag
        done = sealed(folder/'complete.json',ref['receipt_sha256'])
        sha(folder/'latest.pt',ref['checkpoint_sha256'])
        state = torch.load(folder/'latest.pt',map_location='cpu',weights_only=True,mmap=True)
        identity = dict(seed=seed,direction=d,arm=arm,regime='D',order=schedules[f'{seed}-{d}']['order'],
                        lr=ref['lr'],config_sha256=SHARED['b4_config_sha256'],view_order='original-only')
        chunks,thresholds = history(cell,splits,ref)
        check(all(state['identity'][k]==done[k]==v for k,v in identity.items()) and
              state['step']==done['steps']==612 and state['visits']==done['visits']==38560 and
              state['initial']==done['initial_sha256']==ref['initial_sha256'] and done['cutoffs']==thresholds and
              state['next_batch'] is None and state['short_visits']==0 and ref['order']==identity['order'] and
              all(torch.isfinite(t).all() for t in state['model'].values()),tag)
        models[tag]=dict(**prior['inputs']['models'][tag],ar6_chunks=chunks,archive_rows=3379)
        check(all(ref[k]==models[tag][k] for k in ('receipt_sha256','scores_sha256','checkpoint_sha256')),tag)
    check(sum(v['ar6_chunks'] for v in models.values())==336,'A-R6 336 chunks')
    report(RUN/'inputs.json',dict(status='pass',commit=RUN.name,config=meta['config_sha256'],previous=PREV.name,
           previous_receipt=A['receipt_sha256'],input_hashes=shared,dependencies=len(deps),b4=b4,models=models,
           splits={k:len(v) for k,v in splits.items()},overlap=overlap,training_identity=schedules,
           row_negatives=sum(negative(splits[k]) for k in SPLITS),free_bytes=free(),seconds=perf_counter()-start))
    print('B4 D 12/36/72, R6 336 pieces, identity and T0 verified',flush=True)


if __name__=='__main__':
    main()
