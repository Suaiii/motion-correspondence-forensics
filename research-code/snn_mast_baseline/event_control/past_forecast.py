"""Cross-fitted prediction of normalized structural activity using past pixel maps only."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

from bottleneck_refit import SEALS, digest, require


def write(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write('\n')


def stamp(cfg_path):
    return dict(commit=Path('commit.txt').read_text().strip(), config=digest(cfg_path),
                code={p.name: digest(p) for p in sorted(Path('.').glob('*.py'))})


def data(root, cfg, view, only_train_real=False):
    base = root/cfg['base']
    path = base/(view+'.pt')
    require(digest(path) == SEALS['data/'+view+'.pt'] and
            digest(base/'cohort.jsonl') == SEALS['data/cohort.jsonl'], 'input seal')
    meta = {r['sample_id']: r for r in map(json.loads, (base/'cohort.jsonl').read_text().splitlines())}
    pack = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    rows, x = pack['rows'], pack['residual']
    ids = [r['sample_id'] for r in rows]
    n = {'clean': 23557, 'crf32': 10544}[view]
    require(len(meta) == 23557 and len(set(ids)) == len(ids) == n and x.shape == (n,8,7,14,14), 'cache')
    for i, row in zip(ids, rows, strict=True):
        require(row['ancestor_id'] == i and all(meta[i][k] == row[k] for k in
                ('ancestor_id','native_pts','label','generator','real_source','expected_sha256','split')), 'ID binding')
    m = root/cfg['control']/cfg['motion']
    require(digest(m/'receipt.json') == cfg['motion_sha'], 'motion receipt')
    seal = json.loads((m/'receipt.json').read_bytes())
    require(seal['verified'] and seal['script'] == cfg['extractor_sha'], 'motion extractor')
    step = seal['settings']['shard']
    keep = np.array([r['split']=='train' and r['real_source']=='kinetics400' and r['label']==0
                     for r in rows]) if only_train_real else np.ones(n, dtype=bool)
    z, e = [], []
    for j in range(0,n,step):
        name = f'{view}_{j}.npz'
        require(digest(m/name) == seal['files'][name], 'motion seal')
        with np.load(m/name, allow_pickle=False) as part:
            require(part['ids'].tolist() == ids[j:j+step], 'motion IDs')
            sel = keep[j:j+step]
            if sel.any():
                z.append(x[j:j+step,1:,:5][sel])
                e.append(torch.from_numpy(part['E1'][sel]))
    rows = [r for r,k in zip(rows, keep, strict=True) if k]
    z, e = torch.cat(z), torch.cat(e)
    require(len(z)==len(e)==len(rows) and all(v.isfinite().all() and v.min()>=0 for v in (z,e)), 'pixel values')
    route = np.array([int(hashlib.sha256((cfg['fold_prefix']+r['ancestor_id']).encode()).hexdigest(),16)
                      % cfg['folds'] for r in rows])
    return rows, route, z.log1p_(), e.log1p_()


def design(z, e, variant, cfg):
    # Time index 0 of each array represents the first difference (frame 1 minus frame 0).
    corr = e[:,:-1]-z[:,:-1,:3]
    if variant == 'S':
        corr = torch.roll(corr, tuple(cfg['roll']), (-2,-1))
    elif variant == 'H':
        corr = torch.zeros_like(corr)
    else:
        require(variant == 'M', 'condition')
    prev = torch.cat([z[:,:-1], corr], 2)
    return torch.cat((prev[:,:-1],prev[:,1:]), 2)


class Forecast(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(16,width,3,padding=1), nn.SiLU(),
                                    nn.Conv2d(width,width,1), nn.SiLU(), nn.Conv2d(width,3,1))

    def forward(self, x):
        return x[:,:,8:11]+self.layers(x.flatten(0,1)).unflatten(0,(len(x),5))


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    require(shutil.disk_usage('.').free > (10<<30), 'insufficient storage')


@torch.inference_mode()
def check(model, z, e, v, cfg):
    x = design(z,e,v,cfg)
    ref = model(x)
    require(torch.equal(x[:,:,8:11], z[:,1:-1,:3]), 'persistence link')
    if v == 'S':
        other = design(z,e,'M',cfg)
        require(torch.equal(x[:,:,[5,6,7,13,14,15]].flatten(3).sort().values,
                            other[:,:,[5,6,7,13,14,15]].flatten(3).sort().values), 'sham distribution')
    for t in range(5):
        a,b = z.clone(),e.clone()
        a[:,t+2:] += 1
        b[:,t+2:] += 3
        alt = design(a,b,v,cfg)
        require(torch.equal(x[:,:t+1],alt[:,:t+1]) and torch.equal(ref[:,:t+1],model(alt)[:,:t+1]), 'lookahead')


def fit(cfg, v, s, f, x, y, fold, z, e):
    seed = s*10+f
    torch.manual_seed(seed)
    model = Forecast(cfg['width']).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    tr, va = [torch.as_tensor(np.flatnonzero(m),device='cuda') for m in (fold!=f,fold==f)]
    rng = torch.Generator(device='cuda').manual_seed(seed)
    losses, orders = [], hashlib.sha256()
    for _ in range(cfg['epochs']):
        order = tr[torch.randperm(len(tr),generator=rng,device='cuda')]
        orders.update(order.cpu().numpy().tobytes())
        total = x.new_zeros(())
        for j in order.split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss = (model(x[j])-y[j]).square().mean()
            loss.backward()
            opt.step()
            total += loss.detach()*len(j)
        losses.append(total.item()/len(tr))
    path = Path(f'{v}_{s}_{f}.pt')
    torch.save(model.state_dict(),path)
    with torch.inference_mode():
        model.eval()
        check(model,z[:6],e[:6],v,cfg)
        pred = torch.cat([model(x[j]).clamp_min_(0) for j in va.split(cfg['batch'])])
        model.load_state_dict(torch.load(path,weights_only=True))
        sanity = torch.cat([model(x[j]).clamp_min_(0) for j in va.split(cfg['batch'])])
        require(torch.equal(pred,sanity) and pred.isfinite().all(), 'weight reload')
    record = dict(train=len(tr), holdout=len(va), mse=losses, order=orders.hexdigest(), sha=digest(path))
    return record,va,pred


def paired(diff, cfg):
    # [seed, video]; joint seed and ID multiplicities retained across paired conditions.
    rng = np.random.default_rng(cfg['forecast_rng'])
    count, n = diff.shape
    ss = rng.multinomial(count, np.full(count,1/count),size=cfg['draws'])/count
    vals = []
    for k in range(0,len(ss),200):
        weights = ss[k:k+200]
        ix = rng.integers(0,n,size=(len(weights),n))
        vals.extend(np.einsum('cs,sc->c',weights,diff[:,ix].mean(2)))
    return dict(mean=float(diff.mean()), seeds=diff.mean(1).tolist(),
                ci=np.quantile(vals,[.025,.975]).tolist(), positives=int((diff.mean(1)>0).sum()))


def report(metrics, motion, cfg):
    # Each input is [seed, video, step, channel, (squared, absolute)].
    bins = np.searchsorted(np.quantile(motion,np.arange(1,10)/10),motion)
    by_model, by_clip = {}, {}
    for name,g in metrics.items():
        by_clip[name] = g[...,0].mean((2,3))
        by_model[name] = dict(overall=g.mean((0,1,2,3)).tolist(), steps=g.mean((0,1,3)).tolist(),
                              channels=g.mean((0,1,2)).tolist(), seeds=g.mean((1,2,3)).tolist(),
                              bins=[g[:,bins==b].mean((0,1,2,3)).tolist() for b in range(10)])
    contrasts = {i: paired(by_clip[i]-by_clip['M'],cfg) for i in ('H','S','copy')}
    ok = all(contrasts[i]['ci'][0]>0 and contrasts[i]['positives']>=2 for i in ('H','S'))
    return dict(units=['MSE','MAE'], bins=np.bincount(bins).tolist(), risks=by_model, mse_reduction=contrasts,
                proceed=bool(ok and contrasts['copy']['mean']>0))


def main(root, config):
    start = time.monotonic()
    setup()
    cfg = json.loads(config.read_bytes())
    rows,fold,z,e = data(root,cfg,'clean',True)
    require(len(rows)==6000, 'training truth')
    print('verified training real', np.bincount(fold),flush=True)
    z, e = z.cuda(), e.cuda()
    y = z[:,2:,:3]
    motion = np.array([r['mean_motion'] for r in rows])
    weights, orders, results = {}, {}, {}

    def errors(pred):
        delta = pred-y
        return torch.stack([delta.square().mean((-1,-2)),delta.abs().mean((-1,-2))],-1).cpu().numpy().astype(float)

    results['copy'] = np.stack([errors(z[:,1:-1,:3])]*len(cfg['seeds']))
    for v in cfg['variants']:
        x = design(z,e,v,cfg)
        runs = []
        for s in cfg['seeds']:
            pred = torch.full_like(y, float('nan'))
            for f in range(cfg['folds']):
                rec,va,out = fit(cfg,v,s,f,x,y,fold,z,e)
                require(rec['order']==orders.setdefault((s,f),rec['order']), 'unpaired order')
                pred[va] = out
                weights[f'{v}_{s}_{f}'] = rec
                print(v,s,f,'train',round(rec['mse'][-1],7),'s',round(time.monotonic()-start,1),flush=True)
            require(pred.isfinite().all(), 'fold coverage')
            runs.append(errors(pred))
        results[v] = np.stack(runs)
    np.savez('errors.npz', ids=np.array([r['sample_id'] for r in rows]), fold=fold, motion=motion, **results)
    write('weights.json',weights)
    result = report(results,motion,cfg)
    write('receipt.json',dict(**stamp(config), settings=cfg, models=len(weights), folds=np.bincount(fold).tolist(),
                              weights=digest(Path('weights.json')), errors=digest(Path('errors.npz')),
                              verified=True, seconds=time.monotonic()-start, **result))
    print('complete',result['proceed'],digest(Path('receipt.json')))


if __name__=='__main__':
    runs = Path(sys.argv[1])
    with (runs/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(runs,Path(sys.argv[2]))
