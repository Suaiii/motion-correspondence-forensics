"""Reconnect-safe A queue. Pair 101 is a separate stage and must be authorized by a seal."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from core import HELPER, PROJECT, ROOT, read, report, require, sha


def t():
    return datetime.now(timezone.utc).isoformat()


def invoke(argv, log):
    started=monotonic(); start=t()
    with log.open('wb') as f:
        proc=subprocess.run(argv,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT)
    text=log.read_text(); waits=[float(v) for v in re.findall(r'GPU acquired \S+ wait_s ([0-9.]+)',text)]
    out=dict(start=start,finish=t(),wall_s=monotonic()-started,exit=proc.returncode,lock_wait_s=sum(waits),log=log.name)
    return out,text


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('code'); p.add_argument('stage',choices=('101','remaining')); a=p.parse_args()
    config=a.config.resolve(); c=read(config); root=ROOT/'mech_a'/c['run_id']; here=Path(__file__).resolve().parent
    require(here.is_relative_to(root.resolve()) and sha(HELPER)==c['helper_sha256'],'Queue must use a sealed private snapshot and the pinned public helper')
    with (root/'queue.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=='remaining':
            seal=read(root/'seed101-gate.json'); require(seal['pass'] and seal['receipt_sha256']==sha(root/'seed101/ready.json') and seal['commit'], '101 gate missing')
        seeds=c['seeds'][:1] if a.stage=='101' else c['seeds'][1:]
        for s in seeds:
            dest=root/f'seed{s}'; dest.mkdir(exist_ok=True)
            final=dest/'queue.json'
            if final.exists():
                old=read(final); require(old['exit']==0 and old['receipt_sha256']==sha(dest/'ready.json') and sha(dest/'scores.npz')==read(dest/'ready.json')['scores_sha256'] and read(dest/'ready.json')['code_commit']==a.code,'Invalid completed pair')
                continue
            attempt=1
            while (dest/f'attempt{attempt:02}').exists(): attempt+=1
            logs=dest/f'attempt{attempt:02}'; logs.mkdir(); info=dict(seed=s,start=t(),originals={})
            try:
                for arm in c['arms']:
                    meta,text=invoke([sys.executable,str(HELPER),'original',str(s),arm,c['split']],logs/f'{arm}.log')
                    info['originals'][arm]=meta
                    require(meta['exit']==0,'Public original failed; inspect log before resuming')
                    import json
                    obj=json.loads(text.strip().splitlines()[-1]); shared=ROOT/'shared'/f'{s}-{arm}-918-{c["split"]}'
                    require(Path(obj['path'])==shared and obj['status'] in ('hit','created') and sha(shared/'ready.json'), 'Original publication mismatch')
                    meta.update(status=obj['status'], shared_sha256=obj['sha256'], created_gpu_s=obj['details']['gpu_seconds'] if obj['status']=='created' else 0., peak_allocated_bytes=obj['details']['peak_allocated_bytes'])
                    if s==c['seeds'][0]:
                        hit,txt=invoke([sys.executable,str(HELPER),'original',str(s),arm,c['split']],logs/f'{arm}-hit.log')
                        h=json.loads(txt.strip().splitlines()[-1]); require(hit['exit']==0 and h['status']=='hit' and h['sha256']==obj['sha256'],'First pair reuse check failed');meta['verified_hit_s']=hit['wall_s']
                if not (dest/'ready.json').is_file():
                    meta,_=invoke([sys.executable,str(HELPER),'gpu-exec','--',sys.executable,str(here/'replay.py'),str(config),str(s),str(dest),a.code],logs/'replay.log')
                    info['replay']=meta; require(meta['exit']==0,'Replay failure; inspect log before resuming')
                d=read(dest/'ready.json'); require(d['code_commit']==a.code and d['seed']==s and d['config_sha256']==sha(config) and sha(dest/'scores.npz')==d['scores_sha256'],'Replay seal failed')
                info.update(exit=0,finish=t(),receipt_sha256=sha(dest/'ready.json'),attempt=attempt)
                report(final,info); print(s,'sealed',flush=True)
            except Exception as e:
                info.update(exit=1,finish=t(),error=str(e));report(logs/'failed.json',info);raise


if __name__=='__main__': main()
