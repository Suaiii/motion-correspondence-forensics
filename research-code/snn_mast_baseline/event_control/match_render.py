"""CPU only, two new H.264 views. Same native clocks and same clips as structure replay."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
import subprocess
import sys
import time
import numpy as np
import match_run as task
from common import HERE, check, free, lock_new, pin, read, sha
sys.path.append(str(HERE.parent/'event_b'))
import transcode as tc

CFG = read(task.DOC/'stress.json')
DEST = task.OUT/CFG['run']
TEMPLATE = tc.ARGS
ORIGINAL = tc.FOLDER


def identity():
    info = task.version()
    check(sha(task.OUT/'bank4/receipt.json')==CFG['parent'] and not CFG['fitted'],'frozen candidates')
    return dict(**info,protocol=sha(task.DOC/'STRESS.md'),settings=sha(task.DOC/'stress.json'),
                structure=sha(task.OUT/'structure.json'),parent_bank=CFG['parent'])


def panel():
    prior = read(task.OUT/'structure.json')
    sample = task.OUT/'replay/grids.npz'
    check(prior['verified'] and sha(sample)==prior['grid_sha256'],'panel reference')
    with np.load(sample,allow_pickle=False) as g:
        ids,ancestors = (g[k].tolist() for k in ('sample_id','ancestor_id'))
    rows,fails = tc.inputs()
    index = {x['sample_id']:x for x in rows}
    check(not (set(ids)&{r['sample_id'] for r in fails}) and sorted(set(ids))==ids and
          len(ids)==len(set(ancestors))==CFG['n'],'panel composition')
    docs = [index[i] for i in ids]
    check([x['ancestor_id'] for x in docs]==ancestors and
          Counter(map(tc.source,docs))==prior['panel']['counts'],'panel identity')
    return docs


def select(q):
    check(q in (*CFG['render'],32) and TEMPLATE.count('32')==1,'quality')
    tc.FOLDER = ORIGINAL if q==32 else DEST/f'render{q}'
    tc.ARGS = tuple(str(q) if arg=='32' else arg for arg in TEMPLATE)


def validate(rows,q):
    select(q)
    expected = tc.digest(' '.join(tc.ARGS))
    metas = []
    for r in rows:
        path,m = tc.paths(r['sample_id'])
        x = read(m)
        earlier = read(ORIGINAL/'clips'/(tc.digest(r['sample_id'])+'.json'))
        check(x['command_sha256']==expected and sha(path)==x['sha256'] and x['bytes']==path.stat().st_size
              and x['original']==r['expected_sha256'] and x['pts']==r['native_pts'] and
              x['sample_id']==r['sample_id'] and x['n']==r['count'] and
              earlier['full_pts_sha256']==x['full_pts_sha256'],'rendered timeline and bytes')
        metas.append(x)
    return dict(n=len(metas),frames=sum(x['n'] for x in metas),bytes=sum(x['bytes'] for x in metas),
                sha256=tc.digest(json.dumps(metas,sort_keys=True)),args=list(tc.ARGS))


def main():
    import av
    v = identity()
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    ref = read(ORIGINAL/'all.json')
    ff = tc.sha('/usr/bin/ffmpeg')
    check(ref['verified'] and list(TEMPLATE)==ref['args'] and ref['ffmpeg_sha256']==ff and
          ref['av']==av.__version__ and ref['script']==sha(tc.HERE/'transcode.py'),'same toolchain')
    rows = panel()
    free(DEST,2<<30)
    stamp = dict(ffmpeg=ff,av=av.__version__,args=list(TEMPLATE),sample=v['structure'],
                 settings=v['settings'],transcode=ref['script'])
    pin(DEST/'backend.json',stamp)
    all_views = {32:validate(rows,32)}
    for q in CFG['render']:
        select(q)
        (tc.FOLDER/'clips').mkdir(exist_ok=True,parents=True)
        start = time.monotonic()
        with ProcessPoolExecutor(CFG['workers'],initializer=select,initargs=(q,)) as pool:
            for i,r in enumerate(pool.map(tc.render,rows,chunksize=1),1):
                check(r['sample_id']==rows[i-1]['sample_id'],'order')
                if i%64==0 or i==len(rows):
                    free(DEST,1<<30)
                    print(q,i,len(rows),round(time.monotonic()-start,1),flush=True)
        all_views[q] = validate(rows,q)
        pin(tc.FOLDER/'checked.json',all_views[q])
    check(identity()==v,'release changed')
    pin(DEST/'renders.json',dict(**v,verified=True,backend=stamp,views=all_views,free=free(DEST)))
    print('verified',sha(DEST/'renders.json'))


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with lock_new(DEST/'render.lock'):
        main()
