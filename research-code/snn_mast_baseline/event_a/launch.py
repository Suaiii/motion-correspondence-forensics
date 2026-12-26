"""A-only dispatcher. Never trains in the launcher and never waits for a B cache."""
import fcntl
import json
import os
import subprocess
import sys
import time

from common import (BATCHES, CELLS, CFG, GPU_LOCK, HERE, REPO, ROOT, TRAIN, check,
                    free, lock_new, log, model_dir, pin, read, sha, snapshot, write)

VIEWS = tuple(CFG['views'])
OWNER = TRAIN/'queue-a.lock'
STATUS = TRAIN/'a-status.json'
LOG = TRAIN/'a-queue.jsonl'
PY = [sys.executable,'-B','-u']


def cpu_env():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                EVENT_A_TEST_DIR=str(REPO.parent))


def tests():
    subprocess.run([*PY,HERE/'test_event.py'],check=True,env=cpu_env())


def audit(scope):
    result = subprocess.check_output([*PY,HERE/'audit.py',scope],text=True,env=cpu_env())
    info = json.loads(result)
    check(info['verified'] is True and info['commit']==snapshot()['commit'],'audit receipt')
    return info


def admitted(view):
    path=ROOT/'data'/(view+'.ready.json')
    if not path.exists():
        return False
    marker=read(path)
    check(marker.get('verified') is True and (ROOT/'data'/(view+'.pt')).is_file(), 'invalid B ready '+view)
    return True


def report(state, **info):
    obj = dict(state=state,unix=time.time(),pid=os.getpid(),**info)
    write(STATUS,obj)
    log(LOG,event=state,**info)


def status():
    busy=False
    if OWNER.exists():
        with OWNER.open('rb') as f:
            try:
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                busy=True
    last = read(STATUS) if STATUS.is_file() else None
    out = dict(queue_locked=busy, last=last, available=[v for v in VIEWS if (ROOT/'data'/(v+'.ready.json')).is_file()],
               counts={})
    for phase in ('train',*VIEWS):
        name = 'trained.json' if phase=='train' else phase+'.ready.json'
        out['counts'][phase]=sum((model_dir(s,c)/name).is_file() for s,c in CELLS)
    if last and 'arm' in last:
        p = model_dir(last['seed'],last['arm'])/'progress.json'
        if p.is_file():
            out['progress']=read(p)
    return out


def work(fd,seed,arm,phase,code):
    free(TRAIN)
    folder = model_dir(seed,arm)
    marker = folder/('trained.json' if phase=='train' else phase+'.ready.json')
    if marker.exists():
        rec=read(marker)
        obj=rec['identity'] if phase=='train' else rec
        check(rec['verified'] is True and obj['commit']==code['commit'] and obj['seed']==seed and
              obj['arm']==arm and rec['steps']==CFG['steps'] and
              obj['clean_sha256']==read(ROOT/'data/clean.ready.json')['sha256'],f'conflicting endpoint {marker}')
        check(sha(folder/(rec['file'] if phase=='train' else phase+'.npz'))==rec['sha256'], 'damaged '+str(marker))
        if phase!='train':
            check(rec['cache_sha256']==read(ROOT/'data'/(phase+'.ready.json'))['sha256'], 'changed view '+phase)
        return
    report('worker',phase=phase,arm=arm,seed=seed,commit=code['commit'])
    start=time.monotonic()
    # Inherit the A queue lock as well. An orphaned worker cannot overlap a restarted queue.
    subprocess.run([*PY,HERE/'worker.py',str(fd),str(seed),arm,phase],pass_fds=(fd,),check=True,env=cpu_env())
    check(marker.is_file() and read(marker)['verified'] is True, 'worker exited without receipt')
    log(LOG,event='released',phase=phase,arm=arm,seed=seed,seconds=time.monotonic()-start,
        receipt_sha256=sha(marker),free_bytes=free(TRAIN))


def schedule(stage, process, available, gate):
    pending=[]
    if stage in ('all','train'):
        for i,(seed,cells) in enumerate(BATCHES):
            for arm in cells:
                process(seed,arm,'train')
            if stage=='all':
                for arm in cells:
                    process(seed,arm,'clean')
            if i==0:
                gate('first6' if stage=='all' else 'six_train')
    for view in (VIEWS[1:] if stage=='all' else () if stage=='train' else (stage,)):
        if not available(view):
            pending.append(view)
            continue
        for seed,arm in CELLS:
            process(seed,arm,view)
    return pending


def execute(fd, stage, code):
    check(os.path.samestat(os.fstat(fd),OWNER.stat()),'wrong queue lock')
    try:
        pin(TRAIN/'a-version.json',code)
        report('preflight',stage=stage,commit=code['commit'])
        free(TRAIN,128<<20)
        tests()
        pin(TRAIN/'a-engineering.json',dict(**code,synthetic_cpu_passed=True))
        if stage in VIEWS:
            check(all((model_dir(s,c)/'trained.json').is_file() for s,c in CELLS),'prediction-only stage requires trained endpoints')
        def gate(scope):
            report('cpu_verify',scope=scope)
            info = audit(scope)
            write(TRAIN/('a-verified-'+scope+'.json'),info)
            log(LOG,event='verified',scope=scope,models=info['n_models'],views=list(info['checked']))
        pending=schedule(stage,lambda s,c,p:work(fd,s,c,p,code),admitted,gate)
        if stage not in pending:
            gate('present' if stage=='all' and pending else stage)
        report('pending' if pending else 'complete',stage=stage,pending=pending,commit=code['commit'])
    except BaseException as exc:
        report('stopped',stage=stage,error=str(exc),commit=code['commit'])
        raise


def main(args):
    code=snapshot()
    command = args[0] if args else 'status'
    stage = args[1] if len(args)>1 else 'all'
    check(len(args)<=2 and command in ('check','status','start','run','verify','_child'), 'command')
    if command=='check':
        tests()
        print(json.dumps(dict(**code,synthetic_cpu_passed=True,started=False)))
        return
    if command=='status':
        print(json.dumps(dict(**status(),**code),indent=2))
        return
    if command=='verify':
        print(json.dumps(audit(stage),sort_keys=True,indent=2))
        return
    check(stage in ('all','train',*VIEWS), 'stage')
    if command=='_child':
        return execute(int(os.environ['EVENT_A_OWNER_FD']),stage,code)
    check(REPO.parent.parent==ROOT/'code_a', 'unexpected deployment root')
    free(ROOT)
    TRAIN.mkdir(exist_ok=True)
    try:
        owner=lock_new(OWNER)
    except BlockingIOError:
        print(json.dumps(dict(started=False,reason='A queue already active',**status())))
        return
    with owner:
        if not admitted('clean') or (stage in VIEWS and not admitted(stage)):
            print(json.dumps(dict(started=False,reason='B view not ready',stage=stage,waiting=False)))
            return
        check(GPU_LOCK.is_file(),'public GPU lock missing')
        if (TRAIN/'a-version.json').exists():
            check(read(TRAIN/'a-version.json')==code, 'A version already pinned to a different revision')
        fd=owner.fileno()
        if command=='run':
            return execute(fd,stage,code)
        with (TRAIN/'a-console.log').open('ab') as out:
            child=subprocess.Popen([*PY,HERE/'launch.py','_child',stage],pass_fds=(fd,),start_new_session=True,
                                   stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                   env=dict(cpu_env(),EVENT_A_OWNER_FD=str(fd)))
        print(json.dumps(dict(queue_submitted=True,pid=child.pid,stage=stage,commit=code['commit'],
                              status=str(STATUS),log=str(TRAIN/'a-console.log'))))


if __name__=='__main__':
    main(sys.argv[1:])
