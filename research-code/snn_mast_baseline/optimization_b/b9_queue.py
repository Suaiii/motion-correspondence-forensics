"""Execute fixed B9 phases with one public GPU lease per worker."""

import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from b3_data import report
from b4_queue import worker
from b9_common import dataset, setup, validate_prior
from readout import read_json, require, sha


def complete(root,key,name):
    folder = root/'models'/name
    receipt = read_json(folder/'complete.json')
    require(all(receipt[k]==v for k,v in key.items()) and receipt['name']==name and receipt['steps']==612
            and receipt['visits']==38560 and receipt['flips']==0 and receipt['max_abs_delta']<=1e-5,
            f'Endpoint receipt {name}')
    for file,field in [('latest.pt','checkpoint_sha256'),('scores.npz','scores_sha256'),
                       ('selection.json','selection_sha256')]:
        require(sha(folder/file)==receipt[field],f'{name} {file}')
    return receipt


def main(root):
    settings,cfg,refs,prior,key = setup(root)
    for name in ('logs','replay','models'):
        (root/name).mkdir(exist_ok=True)
    for name in ('sources.sha256','snapshot.sha256','frozen-sources.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(root/name)],check=True)
    gate = root/'input-check.json'
    if not gate.is_file():
        started = perf_counter()
        _,_,frozen,indices,_,cal,dev = dataset(prior)
        result = validate_prior(root,prior,refs,frozen,indices,cal,dev)
        del frozen
        script = root/settings['round_directory']/'check_cloud.py'
        archived = json.loads(subprocess.check_output([sys.executable,'-B',str(script)],text=True))
        require(archived['fixed_rate_matches']==72 and archived['status']=='pass','B4 archived score check')
        report(gate,dict(**key,**result,archived=archived,cpu_seconds=perf_counter()-started))
    require(all(read_json(gate)[k]==v for k,v in key.items()), 'Input check identity')
    for label,gpu in [('synthetic-cpu',False),('synthetic-gpu',True)]:
        test = root/'logs'/f'{label}.json'
        if not test.is_file() or read_json(test)['invocations'][-1]['exit_code']!=0:
            setup(root)
            worker(root,label,'test_b9_loss.py',gpu=gpu)
    models = {}
    for seed in cfg['seeds']:
        if seed!=cfg['seeds'][0]:
            require((root/'first-block.json').is_file(), 'Seed 101 acceptance is missing')
        for direction in cfg['train_sources']:
            for arm in cfg['arms']:
                setup(root)
                cell = f'{seed}-{direction}-{arm}'
                replay = root/'replay'/f'{cell}-D.json'
                if not replay.is_file():
                    worker(root,f'replay-{cell}','b9_train.py',(seed,direction,arm,'D','full'),gpu=True)
                datum = read_json(replay)
                require(all(datum[k]==v for k,v in key.items()) and datum['max_abs_delta']<=1e-5
                        and datum['flips']==0,'D replay receipt')
                for method in ('random','hard'):
                    setup(root)
                    name = f'{cell}-{method}'
                    folder = root/'models'/name
                    if not (folder/'complete.json').is_file():
                        if seed==cfg['seeds'][0] and not (folder/'first.json').is_file():
                            worker(root,f'first-{name}','b9_train.py',(seed,direction,arm,method,'first'),gpu=True)
                        worker(root,f'train-{name}','b9_train.py',(seed,direction,arm,method,'full'),gpu=True)
                    models[name] = complete(root,key,name)
        if seed==cfg['seeds'][0]:
            require(len(models)==8 and all(x['resume_step']==4 for x in models.values()),'Seed 101 restart gate')
            report(root/'first-block.json',dict(**key,models=list(models)))
    require(len(models)==24 and len(list((root/'replay').glob('*.json')))==12,'Incomplete B9 matrix')
    for script,name in [('b9_analyze.py','analysis'),('b9_verify.py','verified')]:
        if not (root/f'{name}.json').is_file():
            worker(root,name,script)
    verify = read_json(root/'verified.json')
    require(verify['analysis_sha256']==sha(root/'analysis.json') and verify['max_abs_difference']<1e-12,
            'Independent statistics verifier')
    logs = {p.stem:read_json(p)['invocations'] for p in (root/'logs').glob('*.json')}
    report(root/'receipt.json',dict(**key,run=str(root),models=models,
        b4_replays={p.stem:read_json(p) for p in (root/'replay').glob('*.json')},
        input_check=read_json(gate), verification=verify, execution=logs,
        evidence_sha256={name:sha(root/name) for name in ('analysis.json','verified.json','snapshot.tgz',
                        'input-check.json','sources.sha256','frozen-sources.sha256','first-block.json')},
        minimum_free_bytes=min(shutil.disk_usage(root).free,*(m['free_bytes'] for m in models.values()))))


if __name__=='__main__':
    root = Path(sys.argv[1])
    started = perf_counter()
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = root/'queue-exit.json'
        if path.is_file():
            require(sys.argv[2:]==['resume'] and read_json(path)['exit_code']!=0,'Explicit resume required')
            path.rename(root/f'queue-exit-{path.stat().st_mtime_ns}.json')
        try:
            main(root)
        except BaseException as error:
            report(path,dict(exit_code=1,error=repr(error),seconds=perf_counter()-started))
            raise
        report(path,dict(exit_code=0,seconds=perf_counter()-started))
