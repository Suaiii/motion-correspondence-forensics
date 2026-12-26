"""Sealed extraction of ON/OFF features at the native timestamps, one GPU lease."""
import os
import time
import sys
import numpy as np
import torch
import match_run as main
import match_polarity as op
import swap
from common import GPU_LOCK, HERE, check, free, lock_new, pin, read, sha
from cache import Cache
from engine import configure
from features import archive_compatible_rgb, pixel_residual
sys.path.append(str(HERE.parent/'event_b'))
import original
import views

CFG = read(main.DOC/'polarity.json')
DEST = main.OUT/CFG['run']


def version():
    info = main.version()
    check(sha(main.OUT/'bank4/receipt.json')==CFG['parent'] and sha(main.OUT/'pair1/receipt.json')==CFG['pair'],
          'bank verification')
    return dict(**info,protocol=sha(main.DOC/'POLARITY.md'),settings=sha(main.DOC/'polarity.json'),
                kernel=sha(swap.HERE/'match_polarity.py'), decoder=sha(original.HERE/'original.py'),
                render=sha(original.HERE/'views.py'))


class Clips:
    def __init__(self,rows,view):
        self.rows,self.view = rows,view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]
        if self.view=='clean':
            return original.decode_one(row)
        x,meta = views.render(row,'crf32')
        check(row['native_pts']==meta['rendered_pts'] and meta['rendered_sha256']==row['rendered'],'PTS or bytes')
        return row['sample_id'],x


def prepare(index,cache):
    chosen = []
    for r in cache.rows:
        tag = r['sample_id']
        row = dict(index[tag])
        check(all(row[k]==r[k] for k in (*original.META,'native_pts')),'cache identity')
        if cache.view=='crf32':
            check(r['split']=='development_test' and r['render']['crf']==32,'paired only')
            row['rendered'] = r['render']['rendered_sha256']
        chosen.append(row)
    return chosen


def extract(rows,cache,device,stamp):
    view = cache.view
    path = DEST/view
    path.mkdir(exist_ok=True)
    starts = list(range(0,len(rows),CFG['shard']))
    check(CFG['shard']%CFG['batch']==0,'batching')
    done = 0
    files = {}
    def verify(start):
        result = read(path/f'{start}.json')
        blob = path/f'{start}.npz'
        check(result['version']==stamp and result['sha256']==sha(blob),'shard provenance')
        with np.load(blob,allow_pickle=False) as z:
            part = rows[start:start+CFG['shard']]
            check(all(z[k].tolist()==[r[k] for r in part] for k in ('sample_id','ancestor_id')),'ordered IDs')
            for k in (*CFG['arms'],'activity'):
                x = z[k]
                check(len(x)==len(part) and np.isfinite(x).all(),'finite and aligned')
        files[str(start)] = result['sha256']
        return len(part)
    for start in starts:
        if not (path/f'{start}.json').exists():
            break
        done += verify(start)
    if done<len(rows):
        start = done
        loader = torch.utils.data.DataLoader(Clips(rows[start:],view),batch_size=CFG['batch'],shuffle=False,
            num_workers=CFG['workers'],prefetch_factor=1,worker_init_fn=original.cpu_setup)
        buffers = []
        beginning = time.monotonic()
        for ids,clips in loader:
            n = len(ids)
            check(list(ids)==[r['sample_id'] for r in rows[done:done+n]],'loader row alignment')
            if n<CFG['batch']:
                clips = torch.cat((clips,clips[-1:].expand(CFG['batch']-n,-1,-1,-1,-1)))
            rgb = archive_compatible_rgb(clips.to(device))
            check(torch.equal(pixel_residual(rgb)[:n].cpu(),cache.x[done:done+n,:,:5]),'pixel cache replay')
            outputs = op.all_features(rgb,CFG)
            buffers.append({k:t[:n].cpu().numpy() for k,t in outputs.items()})
            done += n
            if done%CFG['shard'] and done<len(rows):
                continue
            free(path,128<<20)
            lo = ((done-1)//CFG['shard'])*CFG['shard']
            packed = {k:np.concatenate([b[k] for b in buffers]) for k in outputs}
            packed.update({k:np.asarray([r[k] for r in rows[lo:done]]) for k in ('sample_id','ancestor_id')})
            h = swap.save(path/f'{lo}.npz',packed)
            pin(path/f'{lo}.json',dict(version=stamp,n=done-lo,sha256=h))
            check(verify(lo)==done-lo,'shard release')
            buffers = []
            print(view,done,len(rows),round(time.monotonic()-beginning,2),flush=True)
    check(done==len(rows) and len(files)==len(starts),'all inputs')
    cache.unchanged()
    return files


@torch.inference_mode()
def run():
    info = version()
    uuid = main.gpu()
    configure()
    docs = {r['sample_id']:r for r in original.select()}
    clean = Cache('clean')
    crf = Cache('crf32',clean=clean)
    caches = [clean,crf]
    check([len(c.rows) for c in caches]==CFG['n'],'counts')
    stamp = dict(**info,caches={c.view:c.seal['sha256'] for c in caches},torch=str(torch.__version__))
    pin(DEST/'source.json',stamp)
    free(DEST,1<<30)
    guard,device,wait = main.claim(uuid,'polarity',DEST)
    begin = time.monotonic()
    files = {c.view:extract(prepare(docs,c),c,device,stamp) for c in caches}
    check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()) and version()==info,'GPU lock/version')
    pin(DEST/'features.json',dict(**stamp,verified=True,views=files,pixel_exact=CFG['n'],free=free(DEST),
        peak=torch.cuda.max_memory_allocated(),wait_s=wait,elapsed_s=time.monotonic()-begin))
    print('sealed',sha(DEST/'features.json'))


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with lock_new(DEST/'inputs.lock'):
        run()
