"""Frozen-anchor tests of signed, cross-fitted structural prediction errors."""
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from bottleneck_refit import digest, require
from past_forecast import Forecast, data, design, setup, stamp, write


def release(base, config, spec):
    folder = base/spec['forecast_dir']
    require(digest(folder/'receipt.json') == spec['forecast_sha'], 'prediction release')
    t = json.loads((folder/'receipt.json').read_bytes())
    require(t['verified'] and t['proceed'] and t['models']==27 and t['config']==digest(config), 'forecast checks')
    require(all(digest(Path(k))==val for k,val in t['code'].items()), 'same forecaster')
    require(digest(folder/'weights.json')==t['weights'] and digest(folder/'errors.npz')==t['errors'], 'forecast audit')
    return folder, json.loads((folder/'weights.json').read_bytes())


def grid(delta, arm):
    raw = torch.cat([delta.clamp_min(0),(-delta).clamp_min(0)],2).double().flatten(3)
    z = raw/(1+raw)
    if arm=='D':
        error = 0.
        for j in range(5):
            v = z[:,j]*16 + .5*error
            count = (v+.5).floor().clamp_(0,16)
            error = v-count
            z[:,j] = count/16
    mu = z.mean(-1,keepdim=True)
    sd = z.std(-1,correction=0,keepdim=True)
    items = [torch.cat((mu,sd),2).flatten(1)]
    for q in (z-mu,(z-mu)/torch.sqrt(sd.square()+.0004)):
        for a,b in ((q,q),(q[:,:-1],q[:,1:])):
            g = (a @ b.transpose(-1,-2))/196
            items.extend([g.mean(1).flatten(1), g.std(1,correction=0).flatten(1)])
    return torch.cat(items,1)


@torch.inference_mode()
def generate(z,e,fold,v,s,cfg,folder,weights):
    result = {a:np.full((len(z),348),np.nan) for a in 'DF'}
    mse = np.full((len(z),5,3),np.nan)
    network = Forecast(cfg['width']).cuda().eval()
    for f in range(cfg['folds']):
        key = f'{v}_{s}_{f}'
        path = folder/(key+'.pt')
        require(digest(path)==weights[key]['sha'], 'frozen weights')
        network.load_state_dict(torch.load(path,weights_only=True))
        indices = np.flatnonzero(fold==f)
        for start in range(0,len(indices),cfg['batch']):
            ii = indices[start:start+cfg['batch']]
            jj = torch.as_tensor(ii, device='cuda')
            x = design(z[jj],e[jj],v,cfg)
            delta = z[jj,2:,:3]-network(x).clamp_min_(0)
            mse[ii] = delta.square().mean((-1,-2)).cpu().numpy()
            for a in 'DF':
                result[a][ii] = grid(delta,a).cpu().numpy()
    require(all(np.isfinite(x).all() for x in [mse,*result.values()]), 'event coverage')
    return result,mse


def fit(x,y,w,offset,ridge):
    mu, sd = x.mean(0),np.maximum(x.std(0),1e-6)
    a = np.column_stack(((x-mu)/sd,np.ones(len(y))))
    beta = np.zeros(a.shape[1])
    reg = np.full_like(beta,ridge)
    reg[-1] = 0.

    def objective(b):
        z = offset+a@b
        return w@(np.logaddexp(0.,z)-y*z)+.5*reg@(b*b)

    for step in range(50):
        p = np.exp(-np.logaddexp(0.,-(offset+a@beta)))
        grad = a.T@((p-y)*w)+reg*beta
        err = float(abs(grad).max())
        if err<1e-9:
            return (mu,sd,beta),dict(steps=step,error=err,objective=float(objective(beta)))
        b = a*np.sqrt(w*p*(1-p))[:,None]
        direction = np.linalg.solve(b.T@b+np.diag(reg),grad)
        risk = objective(beta)
        for j in range(32):
            candidate = beta-direction*2.**(-j)
            if objective(candidate)<=risk-1e-4*2.**(-j)*(grad@direction)+1e-14:
                beta = candidate
                break
        else:
            raise ValueError('line search')
    raise ValueError('fit convergence')


def training(rows, fold, audit):
    tr = np.array([r['split']=='train' for r in rows])
    y = np.array([r['label'] for r in rows],dtype=float)[tr]
    motion = np.array([r['mean_motion'] for r in rows])[tr]
    real = tr & np.array([r['real_source']=='kinetics400' for r in rows])
    require(all((r['generator']=='pika' if r['label'] else r['real_source']=='kinetics400')
                for i,r in enumerate(rows) if tr[i]), 'class binding')
    require([r['sample_id'] for i,r in enumerate(rows) if real[i]]==audit['ids'].tolist()
            and np.array_equal(fold[real],audit['fold']), 'out of fold route')
    low = (y==0) & (motion<=np.quantile(motion[y==0],.1))
    w = np.where(y,1.,np.where(low,2.5,5/6))/len(y)
    require(len(y)==12000 and y.sum()==6000 and low.sum()==600 and np.isclose(w.sum(),1.),'weights')
    return tr,y,w,real


def score(model,x,offset):
    mu,sd,beta = model
    return offset+((x-mu)/sd)@beta[:-1]+beta[-1]


def main(root,config,releases):
    start = time.monotonic()
    setup()
    spec = json.loads(releases.read_bytes())
    cfg = json.loads(config.read_bytes())
    ctrl = root/cfg['control']
    folder,weights = release(ctrl/cfg['run'],config,spec)
    audit = np.load(folder/'errors.npz', allow_pickle=False)
    require(digest(ctrl/cfg['anchor'])==cfg['anchor_sha'], 'P6')
    prior = np.load(ctrl/cfg['anchor'],allow_pickle=False)
    coef, scores, stats, files = {}, {}, {}, {}
    for view,idx in [('clean','ids'),('crf32','cids')]:
        rows,fold,z,e = data(root,cfg,view)
        z,e = z.cuda(),e.cuda()
        ids = [r['sample_id'] for r in rows]
        require(ids==prior[idx].tolist(), 'anchor identity')
        scores[idx] = prior[idx]
        if view=='clean':
            tr,y,w,real = training(rows,fold,audit)
        else:
            require(not any(r['split']=='train' for r in rows),'no compressed training')
        print('verified',view,len(rows),flush=True)
        for v in cfg['variants']:
            for j,s in enumerate(cfg['seeds']):
                grids, mse = generate(z,e,fold,v,s,cfg,folder,weights)
                file = Path(f'{view}_{v}_{s}.npz')
                require(shutil.disk_usage('.').free > (10<<30), 'insufficient storage')
                np.savez(file, ids=scores[idx], mse=mse, **grids)
                files[file.name] = digest(file)
                if view=='clean':
                    gap = np.max(abs(mse[real]-audit[v][j,...,0]))
                    require(gap < 1e-6, f'fold replay {gap}')
                for mode in spec['modes']:
                    if v!='M' and mode not in ['D+D','F+F']:
                        continue
                    tag = f'{mode}_{v}_{s}'
                    x = grids[mode[-1]]
                    offset = np.zeros(len(rows)) if mode.startswith('solo') else prior[mode[0]+'_P6_'+view]
                    if view=='clean':
                        model,stats[tag] = fit(x[tr],y,w,offset[tr],cfg['ridge'])
                        stats[tag]['max_mse_delta'] = float(gap)
                        for key,u in zip(('mu','sd','beta'),model,strict=True):
                            coef[tag+'_'+key] = u
                    else:
                        model = tuple(coef[tag+'_'+k] for k in ('mu','sd','beta'))
                    logits = score(model,x,offset)
                    require(np.isfinite(logits).all(), 'logits')
                    scores[tag+'_'+view] = logits
                print('fit' if view=='clean' else 'infer',v,s,round(time.monotonic()-start,1),flush=True)
        del z,e
    require(len(stats)==27 and len(scores)==56, 'endpoint count')
    np.savez('models.npz',**coef)
    np.savez('scores.npz',**scores)
    write('receipt.json',dict(**stamp(config), settings=cfg, spec=spec, release_sha=digest(releases), runs=stats,
                              scores=digest(Path('scores.npz')), models=digest(Path('models.npz')), files=files,
                              verified=True,seconds=time.monotonic()-start))
    print('complete',digest(Path('receipt.json')))


if __name__=='__main__':
    runs = Path(sys.argv[1])
    with (runs/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(runs,Path(sys.argv[2]),Path(sys.argv[3]))
