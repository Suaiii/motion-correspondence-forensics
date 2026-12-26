"""Frozen X-CLIP, SD and SF over three verified render sets. One public GPU lock."""
import os
import time
import numpy as np
import torch
import match_run as task
import match_render as render
import swap
from common import GPU_LOCK, check, free, lock_new, pin, read, sha
from match_render import CFG, DEST, tc
from engine import configure, model_hash
import original
import views


class Clips:
    def __init__(self, rows, q):
        self.rows, self.q = rows,q

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        render.select(self.q)
        # The decoder's historical name is 'crf32'. Use its validated bytes/PTS only;
        # the actual CRF/command is taken from each verified render marker.
        x, info = views.render(row,'crf32')
        record = read(tc.paths(row['sample_id'])[1])
        check(info['rendered_pts']==row['native_pts'] and info['rendered_sha256']==record['sha256']
              and record['command_sha256']==tc.digest(' '.join(tc.ARGS)), 'decode binding')
        return row['sample_id'], x


def extract(backbone, rows, q):
    n = CFG['device_batch']
    check(n==original.BATCH==8,'encoder shape')
    batches = torch.utils.data.DataLoader(Clips(rows,q),batch_size=n,shuffle=False,num_workers=6,
            prefetch_factor=1,worker_init_fn=original.cpu_setup)
    results = []
    for i,(ids,pixels) in enumerate(batches):
        check(list(ids)==[r['sample_id'] for r in rows[i*n:i*n+len(ids)]], 'cache ID alignment')
        out = original.forward(backbone,pixels)
        check(all(out[k].isfinite().all() and out[k].dtype==torch.float32 and
                  out[k].shape==(len(ids),*shape) for k,shape in views.SHAPES.items()), 'feature values')
        results.append(out)
        if i%50==0:
            free(DEST,256<<20)
            print('encode',q,i*n+len(ids),flush=True)
    pack = {k:torch.cat([r[k] for r in results]) for k in original.KEYS}
    z = pack['residual']
    check(len(z)==len(rows) and z.amin()>=0 and not z[:,0].any() and not z[:,1,[4,6]].any(),'cache padding')
    return pack


@torch.inference_mode()
def main():
    v = render.identity()
    root = DEST/'renders.json'
    rec = read(root)
    check(rec['verified'] and all(rec[k]==v[k] for k in ('protocol','settings','structure')),'render release')
    uuid = task.gpu()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    configure()
    rows = render.panel()
    x,y,ids,panel = swap.materialize()
    check(ids==[r['sample_id'] for r in rows] and panel==read(task.OUT/'structure.json')['panel'],'panel')
    for q in (32,*CFG['render']):
        check(render.validate(rows,q)==rec['views'][str(q)],'render seals')
    free(DEST,512<<20)
    guard,device,wait = task.claim(uuid,'paired stress',DEST)
    start = time.monotonic()
    backbone = original.get_model()
    grids,files,checks = {},{},{}
    keys = dict(sample_id=np.asarray(ids),ancestor_id=np.asarray([r['ancestor_id'] for r in rows]))
    for q in (32,*CFG['render']):
        pack = extract(backbone,rows,q)
        grids[q] = pack['residual']
        if q==32:
            index = [y.index[i] for i in ids]
            raw = torch.load(tc.DATA/'crf32.pt',weights_only=True,map_location='cpu',mmap=True)
            for k,t in pack.items():
                delta = (t-raw[k][index]).abs().max().item()
                check(delta==0.,('feature replay',k,delta))
                checks[k] = delta
            del raw
        else:
            files[str(q)] = swap.save(DEST/f'crf{q}.npz',dict(**keys,**{k:t.numpy() for k,t in pack.items()}))
    del backbone
    sources,logits = {},dict(**keys)
    for arm in CFG['baseline']:
        for seed in task.SPEC['seeds']:
            net,reference,meta = swap.load(seed,arm,x,y,ids,device)
            key = f'{seed}_{arm}'
            for q,grid in grids.items():
                z = torch.cat([net(t.to(device)).cpu() for t in grid.split(CFG['device_batch'])]).numpy()
                check(z.shape==(len(ids),) and np.isfinite(z).all(),'logits')
                if q==32:
                    checks[key] = swap.compare(z,reference['11'],meta['threshold'])
                logits[key+f'_crf{q}'] = z
            sources[key] = meta
            check(model_hash(net)==meta['state'],'frozen state')
            print(key,'replay',checks[key],flush=True)
    files['logits'] = swap.save(DEST/'logits.npz',logits)
    x.unchanged()
    y.unchanged()
    check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()) and v==render.identity() and read(root)==rec,'revision')
    pin(DEST/'features.json',dict(**v,verified=True,renders=sha(root),models=sources,
        panel=panel,files=files,checks=checks,wait_s=wait,elapsed_s=time.monotonic()-start,free=free(DEST)))
    print('complete',sha(DEST/'features.json'))


if __name__=='__main__':
    with lock_new(DEST/'features.lock'):
        main()
