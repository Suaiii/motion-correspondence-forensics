"""One fixed, resumable A-R7 run, project root. Public GPU lock per D checkpoint."""
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter,time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
from ar7_core import (CELLS, CFG, CONDITIONS, HERE, R6, REFERENCE, RUN, SHARED, check, check_run,
                      free, label, read, report, sealed, sha)


def run_worker(name, script, args=(), gpu=False, verify=False):
    start = perf_counter()
    root = RUN/'logs'
    root.mkdir(exist_ok=True)
    filename = root / (name+'.json')
    logs = read(filename) if filename.exists() else []
    path = root / f'{name}-{len(logs)}.log'
    while path.exists():
        path = path.with_name(path.stem+'-retry.log')
    command = [sys.executable,'-B','-u',str(HERE / script),*map(str,args)]
    if gpu:
        check(script=='ar7_replay.py' and args in CELLS,'GPU is restricted to frozen D')
        sha(Path(SHARED['helper']),SHARED['helper_sha256'])
        command = [sys.executable,'-B',SHARED['helper'],'gpu-exec','--',*command]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TMPDIR=str(RUN/'tmp'),
               TORCH_HOME=str(RUN/'tmp'),CUDA_CACHE_PATH=str(RUN/'tmp'/'cuda'),TRITON_CACHE_DIR=str(RUN/'tmp'/'triton'))
    with path.open('xb') as log:
        job = subprocess.Popen(command, env=env,stdout=log,stderr=log)
        state = dict(name=name,pid=job.pid,start_unix=time(),command=command,free_start=free(),log=path.name)
        report(RUN/'current.json',state)
        print('start',name,job.pid,flush=True)
        code = job.wait()
    wait = re.search(rb'GPU acquired (\S+) wait_s ([\d.]+)',path.read_bytes())
    item = dict(**state,exit_code=code,wall_s=perf_counter()-start,free_end=free(),
                wait_s=float(wait[2]) if wait else None,gpu=bool(wait),log_sha256=sha(path))
    report(filename,[*logs,item])
    check(code==0 and gpu==bool(wait),f'{name} failed, see {path.name}')
    if verify:
        audit = json.loads(path.read_text().strip().splitlines()[-1])
        check(audit['status']=='pass' and audit['commit']==RUN.name and audit['stage']==args[0],name)
        report(RUN/(name+'.json'),audit)
    print('done',name,round(item['wall_s'],2),'s',flush=True)


def completed(job, artifact):
    history = RUN/'logs'/(job+'.json')
    if not artifact.is_file() or not history.is_file():
        return False
    item = read(history)[-1]
    sha(RUN/'logs'/item['log'],item['log_sha256'])
    check(item['exit_code']==0 and read(artifact)['commit']==RUN.name, 'existing receipt '+job)
    return True


def cpu(name, script, args=(), verify=False):
    product = RUN/(name+'.json')
    if not completed(name,product):
        run_worker(name,script,args,verify=verify)
    data = read(product)
    check(data['status']=='pass' and data['commit']==RUN.name,name)
    for key,entry in data.get('exports',{}).items():
        sha(RUN/'export'/(key+'.csv'), entry['sha256'])
    return data


def endpoint(cell):
    name = label(cell)
    path = RUN/'models'/name/'complete.json'
    if not completed(name,path):
        run_worker(name,'ar7_replay.py',cell,gpu=True)
    seal = read(path)
    check(seal['status']=='pass' and seal['commit']==RUN.name and seal['unchanged'] and seal['bn_buffers']>0
          and seal['checkpoint_sha256']==REFERENCE['endpoints'][name+'-D']['checkpoint_sha256']
          and seal['conditions']==list(CONDITIONS) and seal['clips']==3379 and seal['state_sha256']==R6['models'][name]['state_sha256']
          and seal['inputs_sha256']==sha(RUN/'inputs.json')
          and seal['tag']==name and seal['micro']==8, 'endpoint '+name)
    for part,size in [('cal',400),('dev',2979)]:
        t = seal['t0'][part]
        tests = seal['checks'][part]
        check(t['max_abs']<=1e-5 and t['flips']==t['replay_cut_flips']==[0,0] and t['n']==size
              and tests['row_negatives']==4 and all(tests.values()) and
              sum(f['n'] for f in seal['files'] if f['split']==part)==size,'engineering '+name)
    for piece in seal['files']:
        sha(path.parent/piece['name'],piece['sha256'])
    return sha(path)


def main():
    meta = check_run()
    (RUN/'tmp').mkdir(exist_ok=True)
    check(free()>1024**3,'insufficient workspace for diagnostics, stop')
    inputs = cpu('inputs','ar7_inputs.py')
    check(inputs['row_negatives']==12 and inputs['b4']['fixed_rate_matches']==72 and
          len(inputs['models'])==12,'admission')
    models = {}
    for i,cell in enumerate(CELLS,1):
        # The entire output fits in <1 GiB. Never allocate new resources.
        check(free()>512*1024**2,'insufficient workspace for remaining diagnostics, stop')
        models[label(cell)] = endpoint(cell)
        if i==4:
            check(all(k.startswith('101-') for k in models),'four seed-101 endpoints')
            report(RUN/'admission101.json',dict(status='pass',commit=RUN.name,receipts=models))
    check(len(models)==12,'full matrix')
    report(RUN/'admission12.json',dict(status='pass',commit=RUN.name,receipts=models))
    signal = cpu('signal','ar7_signal.py')
    check(signal['admission_sha256']==sha(RUN/'admission12.json'), 'signal before analysis')
    head = cpu('head','ar7_head.py')
    stats = cpu('stats','ar7_stats.py')
    checked = cpu('verify','ar7_verify.py',('stats',),verify=True)
    check(stats['signal_sha256']==head['signal_sha256']==checked['signal_sha256']==sha(RUN/'signal.json') and
          checked['result_sha256']==sha(RUN/'stats.json') and stats['screen']==checked['screen'] and
          checked['comparisons']['max_error']<=CFG['bootstrap_tolerance'],'independent analysis')
    logs = {f.stem:read(f) for f in sorted((RUN/'logs').glob('*.json'))}
    calls = [x for job in logs.values() for x in job]
    summary = {}
    for tag,seal in models.items():
        evidence = sealed(RUN/'models'/tag/'complete.json',seal)
        summary[tag] = dict(seal=seal,**{k:v for k,v in evidence.items() if k not in ('files','layers','dose','conditions')},
                            chunks=len(evidence['files']))
    compact = {key:[{k:v for k,v in z.items() if k not in ('pid','command')} for z in hist] for key,hist in logs.items()}
    gpu = [z for z in calls if z['gpu']]
    check({z['name'] for z in gpu}==set(summary),'GPU commands')
    verification_command = f"CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 {sys.executable} -B {HERE}/ar7_verify.py stats"
    results = dict(manifest=meta,inputs=inputs,signal=signal,head=head,stats=stats,verification=checked,
                   independent_command=verification_command,models=summary,logs=compact,training=False,
                   conditions=CONDITIONS,signal_sha256=sha(RUN/'signal.json'),stats_sha256=sha(RUN/'stats.json'),
                   admissions={k:sha(RUN/(k+'.json')) for k in ('admission101','admission12')},
                   resources=dict(gpu_calls=len(gpu),wait_seconds=sum(i['wait_s'] for i in gpu),
                        gpu_wall_less_wait_s=sum(i['wall_s']-i['wait_s'] for i in gpu),
                        cpu_wall_s=sum(i['wall_s'] for i in calls if not i['gpu']),
                        peak_bytes=max(z['peak_bytes'] for z in summary.values()),
                        peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                        min_free_bytes=min(min(i['free_start'],i['free_end']) for i in calls),
                        model_bytes=sum(p.stat().st_size for p in (RUN/'models').rglob('*') if p.is_file()),
                        readout_bytes=sum(p.stat().st_size for p in (RUN/'readout').glob('*.npz'))),
                   status='complete',exit_code=0,ended_unix=time())
    report(RUN/'export'/'receipt.json',results)
    return dict(status='complete',exit_code=0,receipt_sha256=sha(RUN/'export'/'receipt.json'),ended_unix=time())


if __name__=='__main__':
    check_run()
    with (RUN/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (RUN/'export/receipt.json').exists():
            try:
                outcome = main()
            except BaseException as exc:
                report(RUN/'exit.json',dict(status='stopped',exit_code=1,error=str(exc),ended_unix=time()))
                raise
            report(RUN/'exit.json',outcome)
