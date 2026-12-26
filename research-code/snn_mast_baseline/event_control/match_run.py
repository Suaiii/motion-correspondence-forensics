"""One single-card queue. Every cell locks, resumes and verifies separately."""
import os
import sys
import time
import subprocess
import swap
import event_split as parent
from common import CFG, GPU_LOCK, REPO, ROOT, TRAIN, check, free, lock_new, log, pin, read, sha

DOC = REPO/'research/records/2026-12-26-snn-event-match'
SPEC = read(DOC/'run.json')
OUT = ROOT.parent/SPEC['run']
TRAINING = SPEC['train']


def version():
    v = parent.version()
    check(parent.OUT.name==SPEC['parent'] and sha(parent.OUT/'verification.json')==SPEC['verification'],
          'split parent')
    check(all(SPEC[k]==parent.SPEC[k] for k in ('motion_lte','calibration','micro','min_free_gib',
              'n','held_n','real_n','seeds','type')), 'panel configuration')
    check(TRAINING['steps']==CFG['steps'] and TRAINING['visits']==CFG['visits'] and
          TRAINING['views']==CFG['views'] and TRAINING['train_only']=='clean', 'fit contract')
    return dict(commit=v['commit'], archive=v['archive'], run=OUT.name, plan=sha(DOC/'PLAN.md'),
                config_sha256=sha(DOC/'run.json'), parent=SPEC['verification'])


def gpu():
    from worker import query
    uuid = query('gpu','uuid')[0]
    check(uuid.startswith('GPU-'),'GPU missing')
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    return uuid


def claim(uuid, task, folder):
    import torch
    from worker import acquire
    check(not torch.cuda.is_initialized(),'early CUDA')
    guard, wait = acquire(uuid,task,folder)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    check(torch.cuda.device_count()==1,'single GPU')
    return guard, device, wait


def run(seed, arm):
    start = time.monotonic()
    v = version()
    cfg = TRAINING
    check(seed in SPEC['seeds'] and arm in cfg['cells'], 'endpoint')
    folder = OUT/'train'/f'seed{seed}'/arm
    folder.mkdir(exist_ok=True,parents=True)
    uuid = gpu()
    import torch
    import engine
    from cache import Cache, verify_output
    from match_model import build
    engine.configure()
    with lock_new(folder/'train.lock'):
        clean = Cache('clean')
        groups, order = engine.plan(clean,seed)
        net = build(seed,arm,cfg)
        ident = engine.make_identity(v,seed,arm,clean,net,order)
        old = read(TRAIN/f'seed{seed}'/'SD/identity.json')
        keys = ('seed','initial','epoch_order','clean_sha256','parameters','torch','cuda')
        check(all(ident[k]==old[k] for k in keys),'unpaired initialization or training')
        pin(folder/'identity.json',ident)
        free(folder,512<<20)
        guard,device,wait = claim(uuid,arm,folder)
        terminal = engine.train(folder,clean,groups,net,ident,device,setup=dict(wait_s=wait))
        scores = {}
        for view in cfg['views']:
            data = clean if view=='clean' else Cache(view,clean=clean)
            check(data.summary==read(TRAIN/f'a-{view}.json'),'cache release')
            if not (folder/(view+'.ready.json')).is_file():
                engine.predict(folder,data,net,ident,device)
            scores[view] = verify_output(folder,data,ident,terminal)['sha256']
            del data
        check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()) and v==version(),'changed lock/version')
        pin(folder/'receipt.json',dict(**v,verified=True,seed=seed,arm=arm,predictions=scores,
            steps=terminal['steps'],visits=terminal['visits'],initial=ident['initial'],
            state=terminal['state_sha256'],checkpoint=terminal['sha256'],train_s=terminal['train_seconds'],
            examples_per_sec=terminal['examples_per_sec'],peak_bytes=terminal['peak_allocated']))
        log(folder/'events.jsonl',event='complete',seed=seed,arm=arm,time_s=time.monotonic()-start)


def queue():
    v = version()
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'queue.lock'):
        pin(OUT/'queue.json',v)
        for seed in SPEC['seeds']:
            for arm in TRAINING['cells']:
                free(OUT,512<<20)
                print('endpoint',seed,arm,flush=True)
                subprocess.run([sys.executable,'-B','-u',__file__,str(seed),arm],check=True)
        print('all trained',flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        queue()
    else:
        run(int(sys.argv[1]),sys.argv[2])
