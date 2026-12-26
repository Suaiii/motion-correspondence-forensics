"""One endpoint/phase per process. The descriptor lock survives until worker exit."""
import fcntl
import os
import subprocess
import sys
import time
from time import perf_counter

from common import (CFG, GPU_LOCK, TRAIN, check, free, log, model_dir, pin, read, snapshot)


def query(kind, field):
    return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+field,'--format=csv,noheader,nounits'],
                                   text=True, timeout=20).strip().splitlines()


def acquire(uuid, phase, folder):
    start = perf_counter()
    log(folder/'events.jsonl',event='request_gpu',phase=phase,uuid=uuid)
    fd = os.open(GPU_LOCK,os.O_RDONLY)
    while True:
        free(folder)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(3)
            continue
        if uuid not in query('compute-apps','gpu_uuid'):
            break
        fcntl.flock(fd,fcntl.LOCK_UN)
        time.sleep(5)
    check(os.path.samestat(os.fstat(fd),GPU_LOCK.stat()), 'GPU lock path changed')
    # Deliberately keep fd open for this single-model process, including CUDA teardown.
    log(folder/'events.jsonl',event='gpu_granted',phase=phase,uuid=uuid,wait_s=perf_counter()-start)
    return fd,perf_counter()-start


def main():
    _,lock,seed,arm,phase = sys.argv
    seed = int(seed)
    check(os.path.samestat(os.fstat(int(lock)),(TRAIN/'queue-a.lock').stat()),'queue owner')
    check(phase in ['train',*CFG['views']], 'phase')
    folder = model_dir(seed,arm)
    start = perf_counter()
    free(TRAIN)
    code = snapshot()
    check(read(TRAIN/'a-version.json')==code, 'queue version')
    folder.mkdir(parents=True,exist_ok=True)
    uuid = query('gpu','uuid')[0]
    check(uuid.startswith('GPU-'), 'missing GPU UUID')
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import torch
    from cache import Cache
    from engine import configure, make_identity, plan, predict, train
    from event_model import build
    configure()
    clean = Cache('clean',tensors=phase in ('train','clean'))
    pin(TRAIN/'a-clean.json',clean.summary)
    target = clean
    if phase not in ('train','clean'):
        target = Cache(phase,clean=clean)
        pin(TRAIN/('a-'+phase+'.json'),target.summary)
        if phase.startswith('scale'):
            other = TRAIN/('a-'+('scale320' if phase=='scale480' else 'scale480')+'.json')
            if other.exists():
                check(read(other)['id_sha256']==target.summary['id_sha256'],'nonmatching scale pairs')
    groups, order = plan(clean,seed)
    net = build(seed,arm)
    identity = make_identity(code,seed,arm,clean,net,order)
    shared = {k:v for k,v in identity.items() if k!='arm'}
    pin(folder.parent/'a-pairing.json',shared)
    pin(folder/'identity.json',identity)
    if phase=='train':
        check(not (folder/'trained.json').exists(), 'training already complete')
        check(not any((folder/(v+'.ready.json')).exists() for v in CFG['views']), 'prediction without terminal')
    else:
        check((folder/'trained.json').is_file() and not (folder/(phase+'.ready.json')).exists(), 'inference order')
    check(not torch.cuda.is_initialized(),'CUDA initialized outside public lock')
    prep_s = perf_counter()-start
    fd,wait_s = acquire(uuid,phase,folder)
    check(torch.cuda.device_count()==1,'single GPU only')
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    clean.unchanged()
    target.unchanged()
    free(folder,128 << 20)
    setup = dict(uuid=uuid,cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(device),cpu_setup_s=prep_s,wait_s=wait_s,
                 free_start=free(folder),unix=time.time())
    if phase=='train':
        meta = train(folder,clean,groups,net,identity,device,setup=setup)
    else:
        meta = predict(folder,target,net,identity,device,setup=setup)
    check(os.path.samestat(os.fstat(fd),GPU_LOCK.stat()),'lost GPU lock')
    log(folder/'events.jsonl',event='finished',phase=phase,total_s=perf_counter()-start,
        setup=setup,sha256=meta['sha256'],free_bytes=free(folder),steps=meta['steps'])


if __name__=='__main__':
    main()
