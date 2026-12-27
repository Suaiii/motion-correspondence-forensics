"""Attribution checks only, after sealing the main event study."""
import fcntl
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from bottleneck_refit import digest, require
from bottleneck_audit import Panel, VIEWS, SOURCES
from bottleneck_review import Draws, point, summary, transitions
from past_forecast import Forecast, data, setup, stamp, write
from past_events import release, training, fit, score, grid


def numpy_grid(delta, discrete):
    a = np.concatenate([np.maximum(delta,0),np.maximum(-delta,0)],axis=2).astype(float)
    a = a.reshape(len(delta),5,6,-1)
    bounded = a/(1.+a)
    if discrete:
        encoded = []
        residual = np.zeros_like(a[:,0])
        for t in range(5):
            val = 16*bounded[:,t]+residual/2
            count = np.clip(np.floor(val+.5),0,16)
            residual = val-count
            encoded.append(count/16)
        bounded = np.stack(encoded,axis=1)
    avg = bounded.mean(-1)
    std = bounded.std(-1)
    centered = bounded-avg[...,None]
    parts = [np.concatenate((avg,std),axis=-1)]
    for m in [centered,centered/np.sqrt(std[...,None]**2+.02**2)]:
        for lag in [0,1]:
            c = np.einsum('ltcp,ltdp->ltcd',m[:,:5-lag],m[:,lag:])/196
            parts.extend((c.mean(1),c.std(1)))
    return np.column_stack([q.reshape(len(q),-1) for q in parts])


@torch.inference_mode()
def shifted(z,e,route,cfg,folder,weights,events,view,seed):
    name = f'{view}_M_{seed}.npz'
    ref = np.load(events/name)
    results = np.full((len(z),348),np.nan)
    network = Forecast(cfg['width']).cuda().eval()
    peak = dict(MSE=0.,D=0.,F=0.)
    nominal = {a:ref[a] for a in 'DF'}
    mse = ref['mse']
    for f in range(cfg['folds']):
        key = f'M_{seed}_{f}'
        file = folder/(key+'.pt')
        require(digest(file)==weights[key]['sha'],'forecaster')
        network.load_state_dict(torch.load(file,weights_only=True))
        ids = np.flatnonzero(route==f)
        for j in range(0,len(ids),cfg['batch']):
            take = ids[j:j+cfg['batch']]
            index = torch.as_tensor(take,device='cuda')
            # Construct each step's history independently instead of calling design().
            prev = z[index]
            corr = e[index]-prev[:,:,:3]
            stack = torch.stack([torch.cat((prev[:,t-2],corr[:,t-2],prev[:,t-1],corr[:,t-1]),1)
                                 for t in range(2,7)],1)
            estimate = network(stack).clamp_min(0.)
            err = prev[:,2:,:3]-estimate
            peak['MSE'] = max(peak['MSE'],float(abs(err.square().mean((-1,-2)).cpu().numpy()-mse[take]).max()))
            if j==0:
                for arm in 'DF':
                    test = numpy_grid(err[:12].cpu().numpy(),arm=='D')
                    peak[arm] = max(peak[arm],float(abs(test-nominal[arm][take[:12]]).max()))
            bad = torch.roll(estimate,tuple(cfg['roll']),(-2,-1))
            results[take] = grid(prev[:,2:,:3]-bad,'D').cpu().numpy()
    require(np.isfinite(results).all() and max(peak.values())<1e-9,'independent grids')
    return results,peak


def evaluate(root,cfg,base,main,controls):
    panel = Panel(root)
    draw = Draws(panel,cfg['detector_rng'],cfg['draws'])
    sizes = np.array([(panel.group==k).sum() for k in SOURCES])
    endpoints, raw, boot, pred, source = {},{},{},{},{}
    for k,b,names in [('D',base,['D_P6']),('M',main,[f'D+D_M_{s}' for s in cfg['seeds']]),
                      ('repeat',controls,['repeat']),('copy',controls,['copy']),
                      ('shift',controls,[f'shift_{s}' for s in cfg['seeds']])]:
        stats, decisions, draws = [],[],[]
        for tag in names:
            cal = panel.align(b['ids'],b[tag+'_clean'],panel.cal)
            dev = np.stack([panel.align(b[key],b[tag+'_'+v],panel.dev)
                            for key,v in zip(('ids','cids'),VIEWS,strict=True)])
            metric,hit = point(panel,cal,dev)
            stats.append([metric[v] for v in VIEWS])
            decisions.append(hit)
            draws.append(draw.resample(cal,dev))
        if len(names)==1:
            stats,decisions,draws = stats*3,decisions*3,draws*3
        source[k] = np.array([[v['hits'] for v in pair] for pair in stats]).mean(0)/sizes
        boot[k] = np.einsum('si,svmi->vmi',draw.seed,np.stack(draws))
        raw[k] = np.array([[[v[key] for key in ('recall','recall','equal','fpr','fpr')] for v in pair]
                           for pair in stats])
        pred[k] = np.stack(decisions)
        endpoints[k] = {f:np.mean([[v[f] for v in pair] for pair in stats],0).tolist() for f in
                        ('recall','fpr','equal','low','auc')}
        endpoints[k]['source'] = source[k].tolist()
        print('paired',k,endpoints[k]['recall'],flush=True)
    effects = {}
    for k in ('copy','shift','repeat'):
        for a,b in [('M',k),(k,'D')]:
            q = summary((raw[a]-raw[b]).mean(0),boot[a]-boot[b])
            q.update(counts=transitions(panel,pred[a],pred[b]),source=(source[a]-source[b]).tolist())
            effects[a+' vs '+b] = q
    return dict(endpoints=endpoints,effects=effects,sources=SOURCES)


def run(root,config,diag_path,spec_path):
    start = time.monotonic()
    cfg,diag,spec = [json.loads(k.read_bytes()) for k in (config,diag_path,spec_path)]
    ctrl = root/cfg['control']
    path = ctrl/cfg['run']
    events = path/spec['events_dir']
    require(digest(events/'receipt.json')==diag['parent'] and digest(path/'eval/result.json')==diag['result'], 'main')
    receipt = json.loads((events/'receipt.json').read_bytes())
    require(digest(events/'scores.npz')==receipt['scores'] and digest(ctrl/cfg['anchor'])==cfg['anchor_sha'], 'scores')
    require(all(digest(Path(k))==v for k,v in receipt['code'].items()), 'same heads')
    work = ctrl/diag['old_features']
    require(digest(work/'base.json')==diag['old_sha'],'anchor metadata')
    seals = json.loads((work/'base.json').read_bytes())
    require(all(digest(work/k)==v for k,v in seals.items()),'anchor features')
    roster = json.loads((work/'roster.json').read_bytes())
    folder,weights = release(path,config,spec)
    audit = np.load(folder/'errors.npz')
    base,main = np.load(ctrl/cfg['anchor']),np.load(events/'scores.npz')
    models,stats,controls,peaks = {},{},{},{}
    setup()
    with (root/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        for view,idx in [('clean','ids'),('crf32','cids')]:
            rows,fold,z,e = data(root,cfg,view)
            z,e = z.cuda(),e.cuda()
            require([q['sample_id'] for q in rows]==roster[view]==base[idx].tolist()==main[idx].tolist(),'identity')
            if view=='clean':
                tr,y,w,_ = training(rows,fold,audit)
            controls[idx] = base[idx]
            offset = base['D_P6_'+view]
            def process(key,x):
                if view=='clean':
                    models[key],stats[key] = fit(x[tr],y,w,offset[tr],cfg['ridge'])
                controls[key+'_'+view] = score(models[key],x,offset)
                require(np.isfinite(controls[key+'_'+view]).all(),'finite')
                print(view,key,round(time.monotonic()-start,1),flush=True)
            process('repeat',np.load(work/('D_'+view+'.npy'),mmap_mode='r'))
            process('copy',np.concatenate([grid(t[:,2:,:3]-t[:,1:-1,:3],'D').cpu().numpy()
                                           for t in z.split(cfg['batch'])]))
            for s in cfg['seeds']:
                key = f'shift_{s}'
                x,peaks[view+'_'+key] = shifted(z,e,fold,cfg,folder,weights,events,view,s)
                process(key,x)
            del z,e
        torch.cuda.empty_cache()
    np.savez('scores.npz',**controls)
    np.savez('models.npz',**{k+'_'+q:u for k,m in models.items() for q,u in zip(('mu','sd','beta'),m,strict=True)})
    outcome = evaluate(root,cfg,base,main,controls)
    write('controls.json',dict(**stamp(config),diagnostic=digest(diag_path),runs=stats,peaks=peaks,
                               scores=digest(Path('scores.npz')),models=digest(Path('models.npz')),
                               seconds=time.monotonic()-start,**outcome))
    print('complete',digest(Path('controls.json')))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
