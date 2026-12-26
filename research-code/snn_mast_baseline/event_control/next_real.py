"""Use the locked D/semantic/fusion detectors on the additional K400 real-only development sample."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import json

from next_kval import BASE, CFG, RUN, SRC, HERE, free, lines, save, sha, need
import transcode


def admitted():
    adm = json.loads((RUN/'admission.json').read_bytes())
    need(adm['allowed'] and adm['config']==sha((HERE/'real.json').read_bytes()), 'admission')
    p = RUN/'diagnose.jsonl'
    need(sha(p.read_bytes())==adm['diagnose']['digest'],'new assessment roster')
    rows = lines(p)
    need(len(rows)==len({r['uid'] for r in rows})==CFG['diagnose'], 'roster')
    for r in rows:
        r['native_pts'] = r['pts']
    return rows


def pair(r):
    free()
    transcode.FOLDER = RUN/'render32'
    if r['width']%2 or r['height']%2:
        return dict(sample_id=r['sample_id'], reject='odd_geometry')
    return transcode.render(r)


def render():
    (RUN/'render32/clips').mkdir(parents=True,exist_ok=True)
    rows = admitted()
    with ProcessPoolExecutor(8) as pool:
        items = []
        for i, item in enumerate(pool.map(pair,rows),1):
            need(rows[i-1]['sample_id']==item['sample_id'],'id')
            items.append(item)
            if i%100==0 or i==len(rows):
                print('paired',i,len(rows),free(),flush=True)
    manifest = ''.join(json.dumps(x, sort_keys=True)+'\n' for x in items).encode()
    save(RUN/'render32/results.jsonl',manifest)
    receipt = dict(n=len(items), rejected=sum(bool(r.get('reject')) for r in items),
                   frames=sum(r.get('n',0) for r in items), digest=sha(manifest), code=HERE.name,
                   ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
                   args=list(transcode.ARGS), transcode_script=sha((HERE/'transcode.py').read_bytes()))
    save(RUN/'render32/render.json',json.dumps(receipt,indent=2).encode())
    print(receipt)


if __name__ == '__main__':
    with (RUN/(sys.argv[1]+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'render':render}[sys.argv[1]]()
