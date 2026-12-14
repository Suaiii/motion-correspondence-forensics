"""Disconnect-safe B5 queue with one public GPU lock per frozen model."""

import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from b3_data import report
from b4_queue import worker
from b5_data import VIEWS, cell_name, cells, context, headroom, prepare
from readout import read_json, require, sha
import torch


def accepted(root, cfg, key, cell):
    name = cell_name(cell)
    folder = root / 'models' / name
    if not (folder / 'complete.json').is_file():
        return None
    r = read_json(folder / 'complete.json')
    original = read_json(Path(cfg['input_run']) / 'models' / name / 'complete.json')
    require(all(r[k] == v for k,v in key.items()) and r['name'] == name and r['channel_checks'] == list(VIEWS)
            and r['input_sha256'] == sha(root/'inputs.json') and r['scores_sha256'] == sha(folder/'scores.npz')
            and r['frozen_scores_sha256'] == original['scores_sha256']
            and r['frozen_checkpoint_sha256'] == original['checkpoint_sha256']
            and r['cutoffs'] == original['cutoffs'] and r['dev'] == 2979 and r['calibration'] == 400
            and set(r['endpoints']) == {'00','11'} and all(v['max_abs_delta'] <= cfg['replay_logit_max_abs_diff']
                and v['flips'] == cfg['threshold_flips_allowed'] for v in r['endpoints'].values()),
            f'Replay receipt mismatch: {name}')
    return r


def stage(root, label, script, *args):
    if not (root/f'{label}.json').is_file():
        worker(root,label,script,args)


def exports(root, cfg, key, models, destination=None):
    destination = root if destination is None else destination
    cpu, paths = (read_json(root/f'{stage}.json') for stage in ('cpu','paths'))
    verified = read_json(destination/'verified.json')
    require(len(models) == cfg['gpu_frozen_endpoints'] and verified['cpu_sha256'] == sha(root/'cpu.json')
            and verified['paths_sha256'] == sha(root/'paths.json') and all(
            envelope['input_sha256'] == sha(root/'inputs.json') for envelope in (cpu,paths)), 'Export provenance')
    folder = destination / 'evidence'
    folder.mkdir(exist_ok=True)
    log_data = {name: read_json(root/'logs'/f'replay-{name}.json')['invocations'] for name in models}
    for name, invocations in log_data.items():
        require(invocations[-1]['exit_code']==0 and invocations[-1]['gpu_uuid'], f'Public GPU lease: {name}')
    manifest = {}
    for kind, prefix in [('ERROR_OVERLAP', 'cpu'), ('STRATA', 'cpu'), ('CHANNELS', 'paths')]:
        table = cpu if prefix == 'cpu' else paths
        path = folder / f'B5_{kind}.csv'
        with path.open('w', newline='') as handle:
            writer=csv.writer(handle,lineterminator='\n')
            writer.writerow(('panel','condition','metric','point','lower95','upper95','loo_low','loo_high','valid_draws'))
            for panel, conditions in table['panels'].items():
                for condition, metrics in conditions.items():
                    if condition == 'stratum_counts' or condition.endswith('/small_stratum_counts'):
                        if kind == 'STRATA':
                            for name,count in metrics.items():
                                writer.writerow((panel,'denominator' if condition=='stratum_counts' else condition,name,count,'','','','',''))
                        continue
                    for metric,s in metrics.items():
                        if prefix=='cpu' and (('/strata/' in metric) != (kind=='STRATA')):
                            continue
                        loo=[x for x in s['loo'] if x is not None]
                        writer.writerow((panel,condition,metric,s['point'],*s['ci95'],
                                         min(loo,default=None),max(loo,default=None),s['valid_draws']))
        manifest[path.name] = sha(path)
    sources = ('inputs.json','cpu.json','cases.json','paths.json','first-block.json','sources.sha256',
               'snapshot.tgz')
    report(folder/'B5_RECEIPT.json',dict(**key, run=str(root), control=cfg['control'],
           contract_sha256=cfg['contract_sha256'], exports=manifest,
           cloud_sha256={**{name:sha(root/name) for name in sources},
                         'verified.json':sha(destination/'verified.json')},
           verification_run=str(destination),
           verification_provenance={field:verified[field] for field in
               ('verification_commit','verification_snapshot_sha256','verification_script_sha256') if field in verified},
           b4_reproduction=cpu['b4_reproduction'],
           draws=cfg['bootstrap_draws'], panels=cfg['source_index'], priors=cfg['prior_hashes'],
           strata_cuts=cpu['strata_cuts'], doses=paths['input_doses'], cases=cpu['cases_opaque'],
           checks=verified['panels'], first=read_json(root/'first-block.json'), model_count=len(models),
           maximum_replay_logit_delta=max(v['max_abs_delta'] for r in models.values() for v in r['endpoints'].values()),
           replay_flips=sum(v['flips'] for r in models.values() for v in r['endpoints'].values()),
           cpu_seconds={label:v for label,v in [('cpu',cpu['cpu_seconds']),('channels',paths['cpu_seconds']),
                      ('verification',verified['seconds'])]},
           resources=dict(total_worker_s=sum(r['service_seconds'] for r in models.values()),
               total_source_io_s=sum(r['source_io_seconds'] for r in models.values()),
               lock_wait_s=sum(x['gpu_wait_seconds'] or 0 for group in log_data.values() for x in group),
               peak_gpu_bytes=max(r['peak_bytes'] for r in models.values()),
               minimum_free_bytes=min(headroom(root,cfg), *(r['free_bytes'] for r in models.values())))))
    files = sorted(folder.glob('B5_*'))
    (destination/'evidence.sha256').write_text(''.join(f'{sha(path)}  {path}\n' for path in files))


def main(root):
    cfg,key = context(root)
    for name in ('logs','models'):
        (root/name).mkdir(exist_ok=True)
    expected = (root/'snapshot.sha256').read_text().split()[0]
    require(sha(root/'snapshot.tgz') == expected, 'Preregistration archive digest')
    for entry in ('sources.sha256','frozen-sources.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(root/entry)],check=True)
    if not (root/'inputs.json').is_file():
        prepare(root,cfg,key)
    stage(root,'cpu','b5_analyze.py','cpu')
    require(read_json(root/'cpu.json')['input_sha256']==sha(root/'inputs.json'), 'CPU analysis identity')
    models = {}
    for cell in cells(cfg,('D',)):
        first = root/'first-block.json'
        require(cell[0] == cfg['replay_seed'] or first.is_file(), 'First block engineering gate')
        name = cell_name(cell)
        entry = accepted(root,cfg,key,cell)
        if entry is None:
            headroom(root,cfg)
            worker(root,f'replay-{name}','b5_replay.py',cell,gpu=True)
            entry = accepted(root,cfg,key,cell)
        require(entry is not None, f'Missing accepted replay {name}')
        models[name] = entry
        if len(models) == 4:
            block = dict(**key, models=list(models), maximum_logit_delta=max(v['max_abs_delta']
                         for r in models.values() for v in r['endpoints'].values()),
                         flips=sum(v['flips'] for r in models.values() for v in r['endpoints'].values()),
                         service_seconds=sum(r['service_seconds'] for r in models.values()),
                         minimum_free_bytes=min(r['free_bytes'] for r in models.values()))
            block['remaining_service_estimate_seconds'] = block['service_seconds'] * 13
            if first.is_file():
                require(read_json(first)==block, 'First replay block digest')
            else:
                report(first,block)
    stage(root,'paths','b5_analyze.py','paths')
    stage(root,'verified','b5_verify.py')
    exports(root,cfg,key,models)


if __name__ == '__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    started=perf_counter()
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=root/'queue-exit.json'
        if status.is_file():
            previous=read_json(status)
            require(previous['exit_code']!=0 and sys.argv[2:]==['resume'], 'Terminal queue needs explicit recovery')
            suffix=len(list(root.glob('queue-exit.*.json')))
            status.rename(root/f'queue-exit.{suffix}.json')
        try:
            main(root)
        except BaseException as error:
            report(status, dict(exit_code=1,error=repr(error),seconds=perf_counter()-started))
            raise
        report(status, dict(exit_code=0,seconds=perf_counter()-started))
