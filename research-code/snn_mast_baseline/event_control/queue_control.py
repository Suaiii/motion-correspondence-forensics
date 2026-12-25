"""Second queue: three AN runs and paired readout diagnostics, after main scoring."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'event_a'))
from common import (CELLS, CFG, DOC, GPU_LOCK, REPO, ROOT, TRAIN, atomic, check, free, lock_new,
                    log, pin, read, sha, snapshot, write)
from worker import acquire, query

MAIN = '2138ca16d9c0af1658504ec868ae65cb9b5a00b2'
AN = [(s, 'AN') for s in CFG['seeds']]
LOCK = TRAIN / 'control.lock'
VIEWS = CFG['views']
STATUS = TRAIN / 'control-status.json'
LOG = TRAIN / 'control.log'


def version():
    v = snapshot()
    check(REPO.parent.parent == ROOT/'code_control' and sha(DOC.parent/'PLAN.md')==v['plan_sha256']
          and sha(DOC.parent/'run.json')==CFG['contract_sha256'], 'control archive mismatch')
    return dict(**v, control_sha256=sha(DOC.parent/'control/PROTOCOL.md'), main_commit=MAIN)


def validate_main():
    rec = read(TRAIN/'a-verified-all.json')
    check(rec['verified'] is True and rec['n_models']==24 and rec['commit']==MAIN and
          set(rec['checked'])==set(VIEWS) and rec['clean_sha256']==read(ROOT/'data/clean.ready.json')['sha256'],
          'complete A matrix required')
    for v in VIEWS:
        check(rec['checked'][v]['sha256']==read(ROOT/'data'/(v+'.ready.json'))['sha256'], 'view changed')


def report(state, **info):
    free(TRAIN)
    write(STATUS, dict(state=state,unix=time.time(),pid=os.getpid(),**info))
    print(json.dumps(read(STATUS),sort_keys=True),flush=True)


def execute(fd, stage):
    check(os.path.samestat(os.fstat(fd),LOCK.stat()),'owner')
    try:
        v = version()
        pin(TRAIN/'control-version.json',v)
        validate_main()
        if stage=='train':
            jobs = AN
        else:
            check(read(TRAIN/'control-train.json')['verified'] is True, 'AN first')
            jobs = CELLS+AN
        results = []
        for seed,arm in jobs:
            report('worker', stage=stage, seed=seed, arm=arm)
            subprocess.run([sys.executable,'-B','-u',__file__,'worker',stage,str(fd),str(seed),arm],
                           pass_fds=(fd,),check=True)
            folder = TRAIN/f'seed{seed}'/arm if stage=='train' else ROOT/'masks'/f'seed{seed}'/arm
            for view in VIEWS:
                marker=folder/(view+'.ready.json')
                meta=read(marker)
                check(meta['verified'] is True and meta['commit']==v['commit'] and
                      meta['seed']==seed and meta['arm']==arm and meta['steps']==CFG['steps'] and
                      meta['cache_sha256']==read(ROOT/'data'/(view+'.ready.json'))['sha256'] and
                      meta['sha256']==sha(folder/(view+'.npz')), 'endpoint verification')
                results.append(dict(seed=seed,arm=arm,view=view,sha256=meta['sha256'],n=meta['n']))
        write(TRAIN/f'control-{stage}.json',dict(**v,verified=True,endpoints=results))
        report('complete',stage=stage,n=len(results))
    except BaseException as e:
        report('stopped',stage=stage,error=str(e))
        raise


def submit(stage):
    check(stage in ('train','masks'), 'stage')
    code = version()
    validate_main()
    with lock_new(LOCK) as owner:
        fd=owner.fileno()
        if (TRAIN/'control-version.json').is_file():
            check(read(TRAIN/'control-version.json')==code,'revision changed')
        with LOG.open('ab') as out:
            p=subprocess.Popen([sys.executable,'-B','-u',__file__,'run',stage,str(fd)],pass_fds=(fd,),
                               start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        print(json.dumps(dict(queue_submitted=True,stage=stage,pid=p.pid,**code)))


def worker(stage, fd, seed, arm):
    check(os.path.samestat(os.fstat(fd),LOCK.stat()),'lost control owner')
    check((seed,arm) in (AN if stage=='train' else CELLS+AN),'unregistered endpoint')
    code = version()
    check(read(TRAIN/'control-version.json')==code, 'code changed')
    uuid = query('gpu','uuid')[0]
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import torch
    from cache import Cache, verify_output
    from engine import configure, load_checkpoint, make_identity, model_hash, plan, predict, terminal_check, train
    from event_model import build
    from reference import Dense
    configure()
    folder=TRAIN/f'seed{seed}'/arm
    folder.mkdir(exist_ok=True)
    clean=Cache('clean')
    check(clean.summary==read(TRAIN/'a-clean.json'), 'clean cache')
    targets={'clean':clean}
    for view in VIEWS[1:]:
        targets[view]=Cache(view, clean=clean)
        check(targets[view].summary==read(TRAIN/f'a-{view}.json'), 'view cache')
    groups, order = plan(clean,seed)
    check(order==read(folder.parent/'a-pairing.json')['epoch_order'],'unpaired visit order')
    net = Dense(seed) if arm=='AN' else build(seed,arm)
    ref = code if arm=='AN' else read(TRAIN/'a-version.json')
    identity=make_identity(ref,seed,arm,clean,net,order)
    pin(folder/'identity.json',identity)
    dest=folder if stage=='train' else ROOT/'masks'/folder.parent.name/arm
    dest.mkdir(parents=True,exist_ok=True)
    check(not torch.cuda.is_initialized(),'early CUDA')
    guard, wait_s=acquire(uuid,stage,dest)
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    check(torch.cuda.device_count()==1 and os.path.samestat(os.fstat(guard),GPU_LOCK.stat()), 'GPU lock')
    setup=dict(uuid=uuid,wait_s=wait_s,device=torch.cuda.get_device_name(device))
    for data in targets.values():
        data.unchanged()
    if stage=='train':
        train(folder,clean,groups,net,identity,device,setup=setup)
    terminal=terminal_check(folder,identity,deep=True)
    load_checkpoint(folder,identity,net,device)
    check(model_hash(net)==terminal['state_sha256'], 'terminal hash')
    net.to(device).eval().requires_grad_(False)
    for view,data in targets.items():
        if stage=='train' and not (folder/f'{view}.ready.json').is_file():
            predict(folder,data,net,identity,device,setup=setup)
        meta=verify_output(folder,data,identity,terminal)
        if stage=='masks':
            mask_view(net,device,targets,view,folder,dest,meta,code)
    check(model_hash(net)==terminal['state_sha256'],'weight change in inference')
    log(dest/'events.jsonl',event='complete',stage=stage,arm=arm,seed=seed,**setup)


def mask_view(net,device,targets,view,folder,dest,meta,code):
    import numpy as np
    import torch
    from reference import mask_scores
    picked=targets['scale320'].ids
    data=targets[view]
    check(picked==targets['scale480'].ids, 'scale subsets differ')
    id_set=set(data.ids)
    ids=[s for s in picked if s in id_set]
    check(len(ids)>0 and (view=='crf32' or len(ids)==len(picked)), 'missing original')
    ix=[data.index[s] for s in ids]
    ancestors=np.array([data.rows[i]['ancestor_id'] for i in ix])
    out=dest/f'{view}.npz'
    receipt=dest/f'{view}.ready.json'
    identity={k:meta[k] for k in ('seed','arm','steps','cache_sha256','checkpoint_sha256',
                                    'state_sha256','clean_sha256','view')}
    identity.update(commit=code['commit'],model_commit=meta['commit'],unmasked_sha256=meta['sha256'],
                    n=len(ids),masks=['empty','edge','center'],verified=True)
    if receipt.exists():
        prev=read(receipt)
        check(all(prev[k]==v for k,v in identity.items()) and sha(out)==prev['sha256'],'mask identity')
        return
    with np.load(folder/f'{view}.npz',allow_pickle=False) as z:
        index={k:i for i,k in enumerate(z['sample_id'].tolist())}
        original=z['logit'][[index[s] for s in ids]]
    with np.load(folder/'clean.npz',allow_pickle=False) as z:
        real=z['logit'][:CFG['calibration_real']]
        threshold=np.sort(real)[-51]
    # Keep the original inference batch layout, including its short tail.
    want=set(ix)
    scores={}
    with torch.inference_mode():
        for i,group in enumerate(data.predict.split(CFG['micro'])):
            if not want.intersection(group.tolist()):
                continue
            if not i%64:
                free(dest)
            score,obs=net(data.x[group].to(device),True)
            triple=mask_scores(net,obs['gate'])
            torch.testing.assert_close(score,triple[:,0],rtol=0,atol=0)
            for j,row in zip(group.tolist(),triple.cpu().numpy()):
                if j in want:
                    scores[j]=row
    arr=np.stack([scores[i] for i in ix])
    diff=np.abs(arr[:,0]-original)
    flips=int(((arr[:,0]>threshold)!=(original>threshold)).sum())
    check(np.isfinite(arr).all() and diff.max()<1e-5 and flips==0,'empty mask score or decision changed')
    values=dict(sample_id=np.asarray(ids),ancestor_id=ancestors,empty=arr[:,0],edge=arr[:,1],center=arr[:,2])
    data.unchanged()
    if not out.exists():
        atomic(out,lambda f:np.savez(f,**values))
    with np.load(out,allow_pickle=False) as z:
        check(set(z.files)==set(values) and all(np.array_equal(z[k],v) for k,v in values.items()),'mask readback')
    write(receipt,dict(**identity,sha256=sha(out),empty_max_abs=float(diff.max()),empty_flips=flips))


if __name__ == '__main__':
    args=sys.argv[1:]
    if args[0]=='worker':
        worker(args[1],int(args[2]),int(args[3]),args[4])
    elif args[0]=='run':
        execute(int(args[2]),args[1])
    else:
        submit(args[0])
