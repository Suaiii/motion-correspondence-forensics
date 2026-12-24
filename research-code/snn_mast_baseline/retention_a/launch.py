"""Run one pre-registered frozen matrix. No automatic restart and no other jobs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import fcntl
import json
import re
import resource
import subprocess
import sys
from time import perf_counter,time,time_ns
from contract import (CELLS,COND,HERE,OUT,RUN,S,check,label,load_cell,read,report,sealed,sha,space,validate_snapshot)


def job(name,script,args=(),gpu=False):
    started = perf_counter()
    folder = RUN/'logs'
    folder.mkdir(exist_ok=True)
    path = folder/(name+'.json')
    history = read(path) if path.exists() else []
    log = folder/(name+'-'+str(time_ns())+'.log')
    cmd = [sys.executable,'-B','-u',str(HERE/script),*map(str,args)]
    if gpu:
        check(script=='replay.py' and args in CELLS,'only frozen B4 D')
        sha(S['helper'],S['helper_sha256'])
        cmd = [sys.executable,'-B',S['helper'],'gpu-exec','--',*cmd]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(RUN/'tmp'),TORCH_HOME=str(RUN/'tmp'),
               CUDA_CACHE_PATH=str(RUN/'tmp/cuda'),TRITON_CACHE_DIR=str(RUN/'tmp/triton'))
    status = dict(name=name,log=log.name,start_unix=time(),free_start=space())
    with log.open('xb') as stream:
        process = subprocess.Popen(cmd,stdout=stream,stderr=stream,env=env)
        report(RUN/'current.json',dict(**status,pid=process.pid))
        print('started',name,process.pid,flush=True)
        rc = process.wait()
    wait = re.search(rb'GPU acquired (\S+) wait_s ([\d.]+)',log.read_bytes())
    event = dict(**status,exit=rc,seconds=perf_counter()-started,free_end=space(),gpu=gpu,
                 wait_s=float(wait[2]) if wait else 0,log_sha256=sha(log))
    report(path,[*history,event])
    check(rc==0 and bool(wait)==gpu,'stopped, inspect '+log.name)
    print('passed',name,round(event['seconds'],2),'s',flush=True)
    return log


def completed(name,path):
    file = RUN/'logs'/(name+'.json')
    if not file.exists() or not path.exists():
        return False
    log = read(file)[-1]
    sha(RUN/'logs'/log['log'],log['log_sha256'])
    info = read(path)
    check(log['exit']==0 and info['commit']==RUN.name and info['status']=='pass','invalid existing job '+name)
    return True


def main():
    snap = validate_snapshot()
    (RUN/'tmp').mkdir(exist_ok=True)
    if not completed('inputs',RUN/'inputs.json'):
        job('inputs','inputs.py')
    cpu = read(RUN/'inputs.json')
    check(cpu['snapshot']==snap and cpu['status']=='pass' and cpu['row_negatives']==12 and
          cpu['archived_rate_checks']==288 and len(cpu['models'])==12,'CPU admission')
    models,receipts = {},{}
    for i,cell in enumerate(CELLS,1):
        name = label(cell)
        folder = RUN/'models'/name
        path = folder/'complete.json'
        if not completed(name,path):
            job(name,'replay.py',cell,gpu=True)
        r = read(path)
        with load_cell(cell) as a:
            check(a['scores'].shape==(2979,3) and a['channels'].shape==(2,7) and r['verified']==2979 and
                  r['micro']==8 and r['buffers'] and all(x['fixed_flips']==x['reranked_flips']==[0,0] and
                  x['max_abs']<=1e-5 for x in r['checks'].values()) and r['checks']['empty']['max_abs']==0,'model seal')
        sha(folder/'selection.json',r['selection_sha256'])
        sha(folder/'admission.json',r['admission_sha256'])
        models[name] = sha(path)
        receipts[name] = r
        if i in (4,12):
            report(RUN/f'admitted{101 if i==4 else 12}.json',dict(commit=RUN.name,status='pass',models=models))
    if not completed('stats',RUN/'stats.json'):
        job('stats','stats.py')
    stats = read(RUN/'stats.json')
    check(stats['admitted_sha256']==sha(RUN/'admitted12.json'),'matrix changed')
    for table,d in stats['tables'].items():
        sha(OUT/(table+'.csv'),d['sha256'])
    if not completed('verify',RUN/'verify.json'):
        log = job('verify','verify.py')
        audit = json.loads(log.read_text().strip().splitlines()[-1])
        check(audit['status']=='pass' and audit['commit']==RUN.name,'recount status')
        report(RUN/'verify.json',audit)
    audit = read(RUN/'verify.json')
    check(audit['stats_sha256']==sha(RUN/'stats.json') and audit['gate']==stats['gate'],'independent gate')
    logs = {p.stem:read(p) for p in sorted((RUN/'logs').glob('*.json'))}
    calls = [v for l in logs.values() for v in l]
    gpu = [x for x in calls if x['gpu']]
    wall = sum(x['seconds']-x['wait_s'] for x in gpu)
    paired_s = sum(x['replay_s']+x['replace_s'] for x in receipts.values())
    resource_stats = dict(locked_calls=len(gpu),locked_wall_less_wait_s=wall,wait_s=sum(x['wait_s'] for x in gpu),
            prep_cpu_s=logs['inputs'][-1]['seconds'],statistics_cpu_s=logs['stats'][-1]['seconds'],
            audit_cpu_s=logs['verify'][-1]['seconds'],total_wall_s=time()-min(x['start_unix'] for x in calls),
            peak_bytes=max(x['peak_bytes'] for x in receipts.values()),min_free_bytes=min(min(x['free_start'],x['free_end']) for x in calls),
            peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            train_view_selection_s=sum(x['select_s'] for x in receipts.values()),replay_and_replace_s=paired_s,
            paired_clips_per_s=12*2979/paired_s,forward_clips=sum(x['forward_clips'] for x in receipts.values()),
            diagnostics_bytes=sum(p.stat().st_size for p in (RUN/'models').rglob('*') if p.is_file()))
    report(OUT/'receipt.json',dict(status='complete',exit_code=0,commit=RUN.name,training=False,conditions=COND,
           inputs=cpu,models=receipts,logs=logs,resources=resource_stats,stats=stats,verification=audit,
           independent_command=f'CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 {sys.executable} -B {HERE}/verify.py',ended_unix=time()))
    return dict(status='complete',exit_code=0,receipt_sha256=sha(OUT/'receipt.json'),ended_unix=time())


if __name__=='__main__':
    validate_snapshot()
    with (RUN/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'receipt.json').exists():
            try:
                result = main()
            except BaseException as exc:
                report(RUN/'exit.json',dict(status='stopped',exit_code=1,error=str(exc),ended_unix=time()))
                raise
            report(RUN/'exit.json',result)
        else:
            sha(OUT/'receipt.json',read(RUN/'exit.json')['receipt_sha256'])
