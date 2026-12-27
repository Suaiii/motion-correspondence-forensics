"""Use the locked D/semantic/fusion detectors on the additional K400 real-only development sample."""
from concurrent.futures import ProcessPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import json
from concurrent.futures import ThreadPoolExecutor

from next_kval import BASE, CFG, RUN, SRC, HERE, free, lines, save, sha, need
import transcode

FROZEN = '9ecb6b97331a4824a78b290d4c6c47c8c57b352e6329b44fcc65b9464a5f3894'
PRIOR = {
    'cohort': transcode.COHORT,
    'cache': '138527c09555203cf9b53f893c313d4cec7b8c4ad6e081db236b214dc4386380',
    'balance': '86e2c66f3d2a2184148614d1b68d1b2c0e53818db796be444ca050508e075e47',
    'semantic': 'b4bc713ca5beba13f15debffb9948a2a1a6b1f964099671144a4ed7f9c456caa'
}


def decode(row):
    import features
    need(transcode.sha(row['path']) == row['expected_sha256'], 'input bytes')
    x, pts = features.decode(row['path'])
    need(pts == row['native_pts'] and len(set(pts)) == 8, 'input times')
    return row['sample_id'], x.contiguous()


def batch(reader, frames):
    import features
    import torch
    n = len(frames)
    x = torch.stack(frames + [frames[-1]]*(8-n)).to(reader.device)
    y = features.encode(reader.backbone, features.archive_compatible_rgb(x))
    return y['residual'][:n].cpu().numpy(), y['video'][:n].cpu().numpy()


def replay(reader, weights):
    import torch
    import numpy as np
    import match_detector
    paths = dict(cohort=SRC/'cohort.jsonl', cache=SRC/'clean.pt',
                 balance=BASE/'runs/snn_event_match_20261226_v1/balance1/scores.npz',
                 semantic=SRC.parent/'eval/refs/refs.npz')
    need(all(transcode.sha(p) == PRIOR[k] for k,p in paths.items()), 'prior inputs changed')
    docs = [x for x in lines(paths['cohort']) if not x['label'] and x['split']=='development_test'][:8]
    saved = torch.load(paths['cache'],map_location='cpu',weights_only=True,mmap=True)
    index = {x['sample_id']:i for i,x in enumerate(saved['rows'])}
    ids, frames = zip(*map(decode,docs))
    idx = [index[i] for i in ids]
    need(len(index)==23557 and len(set(idx))==8 and
         all(saved['rows'][i]['expected_sha256']==r['expected_sha256']
             for i,r in zip(idx,docs,strict=True)), 'prior identity')
    raw,v = batch(reader,list(frames))
    for k,x in [('residual',raw),('video',v)]:
        need(np.array_equal(saved[k][idx].numpy(),x), 'prior features: '+k)
    pred = match_detector.predict(raw,weights,v)
    errors = {}
    for name,p,key,score_key in [('temporal','balance','ids','D_trace_rare_clean'),
                                 ('semantic','semantic','sample_id','semantic_logit')]:
        with np.load(paths[p],allow_pickle=False) as z:
            scores = dict(zip(z[key],z[score_key],strict=True))
            need(len(scores)==len(index), 'prior keys')
            err = float(np.max(np.abs(pred[name]-[scores[i] for i in ids])))
            need(err<1e-8, 'prior logit: '+str(err))
            errors[name] = err
    result = dict(n=len(idx), exact_features=True, prior=PRIOR, max_error=errors,
                  selected=sha('\n'.join(ids).encode()))
    print('replay',result,flush=True)
    return result


def transcodes(rows):
    root = RUN/'render32'
    receipt = json.loads((root/'render.json').read_bytes())
    need(receipt['n']==len(rows) and receipt['transcode_script']==transcode.sha(HERE/'transcode.py')
         and receipt['args']==list(transcode.ARGS)
         and receipt['digest']==transcode.sha(root/'results.jsonl'), 'render seal')
    pairs = []
    transcode.FOLDER = root
    for r,x in zip(rows,lines(root/'results.jsonl'),strict=True):
        need(r['sample_id']==x['sample_id'], 'pair ordering')
        if x.get('reject'):
            need(x['reject']=='odd_geometry' and (r['width']%2 or r['height']%2), 'rejection')
            continue
        path, marker = transcode.paths(r['sample_id'])
        need(x==json.loads(marker.read_bytes()) and x['n']==r['count']
             and x['pts']==r['native_pts'] and x['original']==r['expected_sha256']
             and x['command_sha256']==transcode.digest(' '.join(transcode.ARGS)), 'pair')
        pairs.append(dict(r, path=str(path), expected_sha256=x['sha256']))
    need(len(pairs)==len(rows)-receipt['rejected'], 'pair count')
    return pairs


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


def evaluate(rows, reader, weights, view):
    import match_detector
    results = []
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(rows),8):
            part = rows[start:start+8]
            ids, frames = zip(*pool.map(decode,part))
            need(list(ids)==[r['sample_id'] for r in part], 'decode ordering')
            raw,v = batch(reader,list(frames))
            scores = match_detector.predict(raw,weights,v)
            for i,sid in enumerate(ids):
                results.append(dict(sample_id=sid,sha256=part[i]['expected_sha256'],
                                    **{k:float(scores[k][i]) for k in CFG['heads']}))
            if len(results)%200==0 or len(results)==len(rows):
                print(view,len(results),len(rows),free(),flush=True)
    data = ''.join(json.dumps(x,sort_keys=True,allow_nan=False)+'\n' for x in results).encode()
    save(RUN/(view+'.scores.jsonl'),data)
    return dict(n=len(results), sha256=sha(data))


def wilson(x,n):
    z = 1.959963984540054
    half = z*math.sqrt(x*(1.-x/n)+z*z/4.)
    return [(x+z*z/2.+sign*half)/(n+z*z) for sign in (-1,1)]


def metrics(receipt,weights):
    sets = {}
    for view,info in receipt.items():
        path = RUN/(view+'.scores.jsonl')
        need(transcode.sha(path)==info['sha256'], 'scores')
        sets[view] = {r['sample_id']:r for r in lines(path)}
        need(len(sets[view])==info['n'], 'duplicates')
    common = set(sets['crf32'])
    need(common<=set(sets['clean']), 'pairing')
    out = {}
    for i,target in enumerate(CFG['targets']):
        by_head = {}
        for k in CFG['heads']:
            cut = weights['cuts'][k][i]
            flags = {v:{s for s,x in a.items() if x[k]>cut} for v,a in sets.items()}
            stats = {}
            for v,hits in flags.items():
                n = len(sets[v])
                stats[v] = dict(n=n,fp=len(hits),fpr=len(hits)/n,wilson=wilson(len(hits),n))
            a,b = flags['clean']&common, flags['crf32']
            by_head[k] = dict(stats,cut=cut,paired=len(common),new=len(b-a),corrected=len(a-b),
                              both=len(a&b),neither=len(common-(a|b)))
        out[str(target)] = by_head
    return out


def score():
    rows = admitted()
    need(transcode.sha(HERE/'trace_v1.json')==FROZEN, 'model')
    weights = json.loads((HERE/'trace_v1.json').read_bytes())
    need(CFG['targets']==[5,1] and CFG['views']==['clean','crf32'], 'threshold order')
    sys.path.insert(0,str(HERE/'event_control'))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import torch
    import match_detector
    from base import LOCK, XC
    with LOCK.open('rb') as guard, torch.inference_mode():
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                        '--format=csv,noheader'],text=True)
        need(not busy.strip(), 'GPU busy')
        torch.set_num_threads(1)
        reader = match_detector.Video(XC,'cuda:0',weights)
        proof = replay(reader,weights)
        versions = {s:transcode.sha(HERE/s) for s in
                    ['features.py','event_control/match_predict.py','event_control/match_detector.py',
                     'next_real.py','next_kval.py','real.json','trace_v1.json']}
        if sys.argv[1]=='replay':
            return
        paired = transcodes(rows)
        receipt = {v:evaluate(subset,reader,weights,v)
                   for v,subset in [('clean',rows),('crf32',paired)]}
        report = dict(code=HERE.name, scripts=versions, torch=str(torch.__version__), batch=8,
                      admission=transcode.sha(RUN/'admission.json'),
                      render=transcode.sha(RUN/'render32/render.json'), replay=proof,
                      scores=receipt, results=metrics(receipt,weights))
        save(RUN/'results.json',json.dumps(report,indent=2,allow_nan=False).encode())
        print(report['results'])


if __name__ == '__main__':
    with (RUN/(sys.argv[1]+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'render':render,'score':score,'replay':score}[sys.argv[1]]()
