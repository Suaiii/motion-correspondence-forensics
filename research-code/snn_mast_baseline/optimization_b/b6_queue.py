"""Run train-only probing and frozen readout scoring with per-model public GPU leases."""

import csv
import fcntl
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from b3_data import report
from b4_queue import worker
from b6_data import cells, context, free_space, load_inputs, name, prepare
from b6_probe import artifact, identity_fit
from readout import read_json, require, sha
import torch


def run_cell(root,cfg,key,source,cell):
    label = name(cell)
    folder = root/'models'/label
    folder.mkdir(exist_ok=True)
    inputs_sha = sha(root/'inputs.json')
    stages = {}
    for stage in ('train','fit','heldout','scores'):
        gpu = stage in ('train','heldout')
        if not (folder/f'{stage}.json').is_file():
            require(not any((folder/f'{later}.json').is_file() for later in
                            ('train','fit','heldout','scores')[('train','fit','heldout','scores').index(stage)+1:]),
                    'Incomplete predecessor with an already sealed successor')
            free_space(root,cfg)
            worker(root,f'{stage}-{label}','b6_probe.py',(stage,*cell),gpu=gpu)
        receipt = artifact(folder,stage,key,inputs_sha)
        if gpu:
            log = read_json(root/'logs'/f'{stage}-{label}.json')['invocations'][-1]
            require(log['exit_code']==0 and bool(log['gpu_uuid']), 'Public GPU lease missing')
            receipt = {**receipt,'gpu_wait_seconds':log['gpu_wait_seconds']}
        stages[stage] = receipt
    fit = identity_fit(folder,key,inputs_sha,source['models'][label])
    require(stages['heldout']['fit_sha256']==stages['scores']['fit_sha256']==fit['data_sha256'] and
            stages['scores']['heldout_sha256']==stages['heldout']['data_sha256'] and
            stages['scores']['cutoffs_sha256']==sha(folder/'cutoffs.json') and
            stages['train']['model_state_sha256']==stages['heldout']['model_state_sha256'] and
            stages['train']['checkpoint_sha256']==stages['heldout']['checkpoint_sha256'] and
            all(stages['heldout'][split]['threshold_flips']==0 for split in ('dev','cal')),
            'Endpoint fit, threshold and weight identity')
    return stages


def export(root,cfg,key,completed):
    analysis = read_json(root/'analysis.json')
    verify = read_json(root/'verified.json')
    require(verify['analysis_sha256']==sha(root/'analysis.json') and
            len(completed)==cfg['gpu_frozen_endpoints'] and set(verify['panels'])=={'989','993'}, 'Export evidence')
    target = root/'evidence'
    target.mkdir(exist_ok=True)
    files = {}
    for kind in ('operating_points','transitions'):
        path = target/f'B6_{kind.upper()}.csv'
        with path.open('w',newline='') as stream:
            writer = csv.writer(stream,lineterminator='\n')
            writer.writerow(('panel','condition','metric','point','lower95','upper95','count','denominator',
                             *[f'seed_{s}' for s in cfg['seeds']],*[f'omit_{s}' for s in cfg['seeds']]))
            for panel,record in analysis['panels'].items():
                for condition,metrics in record[kind].items():
                    for metric,item in metrics.items():
                        if isinstance(item,dict):
                            writer.writerow((panel,condition,metric,item['point'],*item['ci95'],item.get('count'),
                                             metrics.get('denominator'),*item['per_seed'],*item['leave_one_seed_out']))
                        elif metric!='denominator':
                            writer.writerow((panel,condition,metric,item,None,None,None,metrics['shared_missed']['count']))
        files[path.name] = sha(path)
    gpu = [stages[stage] for stages in completed.values() for stage in ('train','heldout')]
    evidence = {label:{'fit':d['fit']['heads'],'train_sha256':d['fit']['train_sha256'],
          'fit_sha256':d['fit']['data_sha256'],'scores_sha256':d['scores']['data_sha256'],
          'cutoffs':d['scores']['cutoffs'],'heldout_replay':{k:d['heldout'][k] for k in ('cal','dev')}}
        for label,d in completed.items()}
    source = load_inputs(root,key)
    report(target/'B6_RECEIPT.json',dict(**key,control=cfg['control'],run=str(root),exports=files,
        prior_sha256={k:source[k] for k in ('weight_sha256','b4_archive_sha256','b5_inputs_sha256')},
        cloud_sha256={n:sha(root/n) for n in ('snapshot.tgz','sources.sha256','inputs.json','first-block.json',
                                             'analysis.json','verified.json')}, draw_count=analysis['draws'],
        original_b4_max_error=analysis['original_b4_max_error'],decision=analysis['decision'],
        panels=source['panel'],models=evidence,verification=verify['panels'],
        seconds=dict(inputs=source['seconds'],analysis=analysis['seconds'],verification=verify['seconds'],
            gpu_workers=sum(g['seconds'] for g in gpu),gpu_wait=sum(g['gpu_wait_seconds'] for g in gpu)),
        minimum_free_bytes=min([source['free_bytes'],free_space(root,cfg),*[g['free_bytes'] for g in gpu]]),
        peak_gpu_bytes=max(g['peak_gpu_bytes'] for g in gpu)))
    (root/'evidence.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in sorted(target.iterdir())))


def main(root):
    cfg,key = context(root)
    require(sha(root/'snapshot.tgz')==(root/'snapshot.sha256').read_text().split()[0], 'Registered snapshot')
    for manifest in ('sources.sha256','frozen-sources.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(root/manifest)],check=True)
    for folder in ('models','logs'):
        (root/folder).mkdir(exist_ok=True)
    if not (root/'inputs.json').is_file():
        prepare(root,cfg,key)
    source = load_inputs(root,key)
    completed = {}
    for cell in cells(cfg):
        first = root/'first-block.json'
        require(cell[0]==cfg['replay_seed'] or first.is_file(), 'First seed acceptance absent')
        completed[name(cell)] = run_cell(root,cfg,key,source,cell)
        if len(completed)==4:
            selected = [r[stage] for r in completed.values() for stage in ('train','heldout')]
            service = sum(r['seconds'] for r in selected)
            record = dict(**key,cells=list(completed),probe_count=8,
                elapsed_worker_seconds=service,remaining_worker_seconds_estimate=13*service,
                rows_per_worker_second=4*(798+2*(400+2979))/service,
                peak_gpu_bytes=max(r['peak_gpu_bytes'] for r in selected),
                minimum_free_bytes=min(r['free_bytes'] for r in selected),
                gate_tokens=['batch',8,196,256],probe_outputs=['batch',256])
            if first.is_file():
                require(read_json(first)==record, 'First-block identity')
            else:
                report(first,record)
    for stage,entry in [('analysis','b6_analyze.py'),('verified','b6_verify.py')]:
        if not (root/f'{stage}.json').is_file():
            worker(root,stage,entry)
    export(root,cfg,key,completed)


if __name__=='__main__':
    torch.set_num_threads(2)
    target = Path(sys.argv[1])
    began = perf_counter()
    with (target/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exit_path = target/'queue-exit.json'
        require(not exit_path.is_file(), 'Terminal run must be preserved')
        try:
            main(target)
        except BaseException as error:
            report(exit_path,dict(exit_code=1,error=repr(error),seconds=perf_counter()-began))
            raise
        report(exit_path,dict(exit_code=0,seconds=perf_counter()-began))
