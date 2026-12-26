"""Rebuild raw structural changes and cross denominators before spatial pooling."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import match_run as task
import swap
from common import HERE, ROOT, check, free, lock_new, pin, read, sha
from match_run import SPEC, OUT, parent
from material import DATA, name, records, COHORT
from rates import evaluate, HELD, REAL
from engine import configure, model_hash
from features import archive_compatible_rgb
sys.path.append(str(HERE.parent/'event_b'))
import original
import views

CONF = SPEC['diagnostic']
CELLS = CONF['cells']


class Clips:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        key, clean = original.decode_one(row)
        crf, meta = views.render(row,'crf32')
        check(row['native_pts']==meta['rendered_pts'] and key==row['sample_id'],'native pair')
        return key, clean, crf


def structure(frames):
    n,t,_,h,w = frames.shape
    red,green,blue = frames.unbind(2)
    y = (0.299*red + 0.587*green + 0.114*blue).reshape(-1,1,h,w)
    k = y.new_tensor([[[0,1,0],[1,-4,1],[0,1,0]],
                      [[-1,0,1],[-2,0,2],[-1,0,1]],
                      [[-1,-2,-1],[0,0,0],[1,2,1]]])
    lap,dx,dy = F.conv2d(y,k[:,None],padding=1).reshape(n,t,3,h,w).unbind(2)
    edge = (dx.square()+dy.square()+1e-6).sqrt()
    u = -0.169*red-0.331*green+0.5*blue
    v = 0.5*red-0.419*green-0.081*blue
    def change(a):
        return torch.cat((torch.zeros_like(a[:,:1]),a.diff(dim=1).abs()),1)
    x = torch.stack((change(lap),change(edge),change(u)+change(v)),2)
    return x,x.mean((2,3,4),keepdim=True)


def reconstruct(x,y,ids,device):
    check(sha(DATA/'cohort.jsonl')==COHORT,'media index')
    rows = {r['sample_id']:r for r in records(DATA/'cohort.jsonl')}
    loader = torch.utils.data.DataLoader(Clips([rows[i] for i in ids]),batch_size=8,num_workers=6,
                                         prefetch_factor=1,worker_init_fn=original.cpu_setup)
    results = {k:[] for k in CELLS}
    means = []
    errors = []
    for i,(keys,clean,crf) in enumerate(loader):
        n = len(keys)
        check(list(keys)==ids[i*8:i*8+n],'reconstruction IDs')
        pair = []
        for clip in (clean,crf):
            if n<8:
                clip = torch.cat((clip,clip[:1].expand(8-n,-1,-1,-1,-1)))
            pair.append(structure(archive_compatible_rgb(clip.to(device))))
        means.append(torch.stack([a[:n].mean((-1,-2)) for a,_ in pair],1).cpu())
        for k in CELLS:
            a,b = map(int,k)
            raw = pair[a][0]/(pair[b][1]+CONF['eps'])
            pooled = F.adaptive_avg_pool2d(raw.flatten(0,1),(14,14)).unflatten(0,(8,8))[:n].cpu()
            if a==b:
                obj = [x,y][a]
                ref = obj.x[[obj.index[s] for s in keys],:,:3]
                errors.append(float((pooled-ref).abs().max()))
                check(errors[-1]<CONF['max_error'], ('rebuild discrepancy',k,errors[-1]))
            results[k].append(pooled)
        if i%20==0:
            free(OUT)
            print('reconstructed',8*i+n,'max diff',max(errors),flush=True)
    return {k:torch.cat(v) for k,v in results.items()},torch.cat(means),max(errors)


def trace(net,grid,rest,device):
    out = {k:[] for k in CELLS}
    for i,tail in enumerate(rest.split(8)):
        features = {}
        for k in CELLS:
            r = grid[k][8*i:8*i+len(tail)]
            x = torch.cat((r,tail),2).to(device)
            logit,obs = net(x,True)
            current = {'r':x[:,1:,:3], **{a:obs[a][:,1:,:3] for a in ('write','norm','levels')}}
            if k=='00':
                features = current
            delta = [(a-features[j]).abs().flatten(1).mean(1) for j,a in current.items()]
            changed = current['levels'].ne(features['levels']).flatten(1).float().mean(1)
            out[k].append(torch.stack([logit,*delta,changed],1).cpu())
    return {k:torch.cat(v).numpy() for k,v in out.items()}


def report(src,mu,levels):
    st = {}
    for group in ('held','real',*HELD):
        pick = np.isin(src,HELD) if group=='held' else src==(REAL if group=='real' else group)
        means = mu[pick,:,1:].numpy().reshape(-1,2,7,3)
        avg = means.mean((0,2))
        ratio = (means[:,1].mean(2)+1e-6)/(means[:,0].mean(2)+1e-6)
        st[group] = dict(n=int(pick.sum()),raw_mean=avg.tolist(),
                         median_ratio=float(np.median(ratio)),p10_p90=np.quantile(ratio,[.1,.9]).tolist(),
                         silent=[int((means[:,j].mean(2)==0).sum()) for j in (0,1)],
                         trace={k:v[pick].astype(float).mean(0).tolist() for k,v in levels.items()})
    return st


@torch.inference_mode()
def main():
    start = time.monotonic()
    v = task.version()
    free(OUT,512<<20)
    uuid = task.gpu()
    configure()
    x,y,ids,panel = swap.materialize()
    prior = read(parent.OUT/'a_receipt.json')
    check(prior['verified'] and panel==prior['panel'] and
          sha(parent.OUT/'a_receipt.json')==read(parent.OUT/'verification.json')['files']['a_receipt'],
          'previous panel receipt')
    src = np.asarray([name(x.rows[x.index[i]]) for i in ids])
    ancestors = np.asarray([x.rows[x.index[i]]['ancestor_id'] for i in ids])
    sid = np.asarray(ids)
    guard,device,wait = task.claim(uuid,'rebuild',OUT)
    grids,means,err = reconstruct(x,y,ids,device)
    folder = OUT/'replay'
    folder.mkdir(exist_ok=True)
    raw = swap.save(folder/'grids.npz',dict(sample_id=sid,ancestor_id=ancestors,means=means.numpy(),
                                            **{k:g.numpy() for k,g in grids.items()}))
    outcomes = {}
    for seed in SPEC['seeds']:
        net,_,meta = swap.load(seed,'SD',x,y,ids,device)
        key = f'{seed}-SD'
        ref = parent.OUT/'predictions'/(key+'.npz')
        previous = prior['endpoints'][key]
        check(sha(ref)==previous['sha256'] and meta==previous['model'],'changed endpoint')
        cal = np.load(ROOT/f'train/seed{seed}/SD/clean.npz',allow_pickle=False)['logit'][:1000]
        cuts = np.sort(cal)[[-51,-11]].astype(float)
        check(cuts[0]==meta['threshold'],'calibration')
        for b,obj in enumerate((x,y)):
            tag = f'{seed}-{obj.view}'
            rest = obj.x[[obj.index[i] for i in ids],:,3:]
            z = trace(net,grids,rest,device)
            with np.load(ref,allow_pickle=False) as old:
                check(np.array_equal(sid,old['sample_id']) and np.array_equal(ancestors,old['ancestor_id']),'IDs')
                tests = {k:swap.compare(z[k][:,0],old[k[0]+str(b)*2],cuts[0]) for k in ('00','11')}
            h = swap.save(folder/(tag+'.npz'),dict(sample_id=sid,ancestor_id=ancestors,**z))
            estimates = {k:evaluate(a[:,0],src,cuts) for k,a in z.items()}
            outcomes[tag] = dict(metrics=estimates,checks=tests,sha256=h,trace=report(src,means,z))
            print('recalls',tag,[round(m['recall'],5) for m in estimates.values()],flush=True)
        check(model_hash(net)==meta['state'],'model mutation')
    x.unchanged()
    y.unchanged()
    check(v==task.version(),'replay version')
    pin(OUT/'structure.json',dict(**v,verified=True,grid_sha256=raw,cache_max_abs=err,panel=panel,
        rows=['score','r_mad','write_mad','norm_mad','level_mad','level_changed'],results=outcomes,
        elapsed_s=time.monotonic()-start,wait_s=wait,free_bytes=free(OUT)))


if __name__=='__main__':
    with lock_new(OUT/'rebuild.lock'):
        main()
