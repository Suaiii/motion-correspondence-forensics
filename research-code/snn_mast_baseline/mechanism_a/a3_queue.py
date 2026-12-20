"""Durable staged A3 queue; public GPU lock covers each child separately."""
import argparse
import fcntl
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from core import HELPER, PROJECT, read, report, require, sha


def resume_check(root):
    import torch
    torch.set_num_threads(2)
    v=[torch.load(root/'smoke'/d/'latest.pt',map_location='cpu',weights_only=True) for d in ('resumed','uninterrupted')]
    def same(x,y):
        if type(x)!=type(y):return False
        if isinstance(x,torch.Tensor):return torch.equal(x,y)
        if isinstance(x,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)):return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
        return x==y
    keys=('update','visits','history','first_step','model','optimizer','scheduler','block','torch_rng','cuda_rng','sampler','initial_sha256')
    require(all(same(v[0][k],v[1][k]) for k in keys) and v[0]['update']==8,'Real process-boundary 4→8 resume does not match')
    report(root/'resume-check.json',dict(passed=True,interrupted_at=4,compared_at=8,exact_keys=keys))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('commit');p.add_argument('stage',choices=('first','remaining'));a=p.parse_args()
    c=read(a.config);root=PROJECT/c['run'];here=Path(__file__).resolve().parent
    require(sha(HELPER)==c['helper_sha256'] and root.resolve() in here.parents,'Only run pinned helper and private snapshot')
    with (root/'queue.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def work(seed,arm,mode):
            name=f'{seed}-{arm}-{mode}'; d=root/'jobs';d.mkdir(exist_ok=True)
            final=d/(name+'.json')
            if final.exists():
                require(read(final)['exit']==0,'Final queue receipt error');return
            n=1
            while (d/f'{name}-{n}.log').exists():n+=1
            log=d/f'{name}-{n}.log'; start=monotonic()
            cmd=[sys.executable,str(HELPER),'gpu-exec','--',sys.executable,'-u',str(here/'a3_train.py'),str(a.config.resolve()),a.commit,str(seed),arm,mode]
            with log.open('xb') as f: x=subprocess.run(cmd,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT)
            waits=re.findall(r'GPU acquired \S+ wait_s ([0-9.]+)',log.read_text()); receipt=dict(seed=seed,arm=arm,mode=mode,exit=x.returncode,wall_s=monotonic()-start,wait_s=sum(map(float,waits)),attempt=n,log=log.name)
            report(final if x.returncode==0 else d/f'{name}-{n}-failed.json',receipt)
            require(x.returncode==0,f'{name} failed; retain log {log.name}');print(name,'sealed',flush=True)
        if a.stage=='first':
            for arm in ('i1d1','i1d0'):work(101,arm,'frozen')
            for mode in ('interrupt','resume','uninterrupted'):work(101,'i0d1',mode)
            resume_check(root)
        else:
            g=read(root/'first-admission.json'); require(g['passed'] and g['config_sha256']==sha(a.config) and all(sha(root/f)==h for f,h in g['receipts'].items()),'First gate missing or changed')
        for i,seed in enumerate(c['seeds']):
            if (seed==101)!=(a.stage=='first'):continue
            for arm in c['arms'][::(-1 if i%2 else 1)]:work(seed,arm,'full')
        report(root/f'{a.stage}-exit.json',dict(exit=0,commit=a.commit,config_sha256=sha(a.config)))


if __name__=='__main__':main()
