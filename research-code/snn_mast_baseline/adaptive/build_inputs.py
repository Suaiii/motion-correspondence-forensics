"""Replay per-seed innovations, then average forecasts BEFORE forming signed errors."""
from fractions import Fraction
from time import perf_counter
import numpy as np
import torch

from setup13 import (BASE, CFG, DATA, LOCK, PREV, RUNS, ROOT, SEEDS, VIEWS, atomic, check,
                     free, id_hash, lock_new, mask, pin, provenance, read, sha, tensor_sha, write)
from bottleneck_refit import SEALS
from past_events import grid, training, fit, score
from past_forecast import Forecast, check as causal_check, data, design, setup


def parent():
    pc = read(PREV/'config.json')
    spec = read(PREV/'release.json')
    base = RUNS/pc['control']
    forecast, events = (base/pc['run']/spec[k+'_dir'] for k in ('forecast','events'))
    check(forecast == RUNS/CFG['input']['forecaster'] and pc['seeds'] == SEEDS and
          all(pc[k] == CFG['input'][k] for k in ('folds','fold_prefix','base')), 'parent definition')
    fr, er = [read(PREV/(k+'.json')) for k in ('forecast','events')]
    for path, desc, rec in [(forecast, 'forecast', fr), (events, 'events', er)]:
        check(sha(path/'receipt.json') == sha(PREV/(desc+'.json')) and rec['verified'] and
              rec['config'] == sha(PREV/'config.json'), 'release: '+desc)
        for name, expected in rec['code'].items():
            check(sha(BASE/'event_control'/name) == expected, 'prediction code '+name)
    check(fr['proceed'] and fr['models']==27 and fr['weights']==sha(forecast/'weights.json') and
          fr['errors']==sha(forecast/'errors.npz') and er['release_sha']==sha(PREV/'release.json') and
          sha(base/pc['anchor'])==pc['anchor_sha'], 'parent files')
    return pc, forecast, events, read(forecast/'weights.json'), er['files']


def validate_view(view, rows, original):
    for r in rows:
        pts = list(map(Fraction, r['native_pts']))
        check(r['condition']==view and len(pts)==8 and pts==sorted(pts), 'PTS or condition')
        if view == 'crf32':
            x = original[r['sample_id']]
            check(all(r[k]==x[k] for k in ('label','generator','real_source','ancestor_id','native_pts',
                                          'expected_sha256','split')) and r['split']=='development_test', 'unpaired')
            render = r['render']
            check(render['crf']==32 and render['render']=='h264' and len(render['rendered_sha256'])==64 and
                  list(map(Fraction,render['rendered_pts']))==pts, 'rendered PTS')


def assemble(raw, delta):
    check(raw.dtype==delta.dtype==torch.float32 and raw.shape[1:]==(8,7,14,14) and
          delta.shape==(len(raw),5,3,14,14) and raw.min()>=0, 'grid contract')
    x = raw.new_zeros((len(raw), *CFG['input']['shape']))
    x[:,:,:7] = raw
    x[:,3:,7:10] = delta.clamp_min(0)
    x[:,3:,10:] = (-delta).clamp_min(0)
    check(not x[:,~mask()].count_nonzero() and torch.equal(x[:,3:,7:10]-x[:,3:,10:], delta), 'padding or signs')
    x.div_(1+x)
    check(x.isfinite().all() and x.max()<=1 and not (x[:,:,7:10]*x[:,:,10:]).count_nonzero(), 'coded grids')
    return x


@torch.inference_mode()
def replay(view, ids, fold, z, e, pc, forecast, events, weights, files, audit, real):
    net = Forecast(pc['width']).cuda().eval()
    total = torch.zeros_like(z[:,2:,:3])
    gaps = {}
    for k,seed in enumerate(SEEDS):
        old = events/f'{view}_M_{seed}.npz'
        check(sha(old)==files[old.name], 'old event seal')
        with np.load(old,allow_pickle=False) as prior:
            check(prior['ids'].tolist()==ids, 'prior IDs')
            ref = {key:prior[key] for key in ('mse','D','F')}
        if view=='clean':
            check(np.max(abs(ref['mse'][real]-audit['M'][k,...,0])) < 1e-6, 'training truth replay')
        gaps[seed] = {key:0. for key in ref}
        for f in range(pc['folds']):
            key = f'M_{seed}_{f}'
            path = forecast/(key+'.pt')
            check(sha(path)==weights[key]['sha'] and weights[key]['holdout']==int((audit['fold']==f).sum()),'weights')
            net.load_state_dict(torch.load(path,weights_only=True))
            if view=='clean':
                ix = np.flatnonzero(real & (fold==f))[:6]
                causal_check(net,z[ix],e[ix],'M',pc)
            idx = np.flatnonzero(fold==f)
            for j in range(0,len(idx),pc['batch']):
                ii = idx[j:j+pc['batch']]
                jj = torch.as_tensor(ii,device='cuda')
                x = design(z[jj],e[jj],'M',pc)
                pred = net(x).clamp_min_(0)
                total[jj] += pred
                d = z[jj,2:,:3]-pred
                for name,value in [('mse',d.square().mean((-1,-2))), ('D',grid(d,'D')), ('F',grid(d,'F'))]:
                    err = float(np.max(abs(value.cpu().numpy()-ref[name][ii])))
                    check(err<CFG['input']['replay_max_abs_lt'], (view,seed,name,err))
                    gaps[seed][name] = max(gaps[seed][name], err)
        print('replayed', view, seed, gaps[seed], flush=True)
    delta = z[:,2:,:3]-total/len(SEEDS)
    matrices = {a:torch.cat([grid(b,a).cpu() for b in delta.split(pc['batch'])]).numpy() for a in 'DF'}
    return delta.cpu(), matrices, gaps


def anchors(view, tr, y, w, grids, prior, coefs, stats, scores):
    scores['D_P6_'+view] = prior['D_P6_'+view]
    for tag in CFG['anchors']['refit_once']:
        offset = prior[tag[0]+'_P6_'+view]
        x = grids[tag[2]]
        if view=='clean':
            model,stats[tag] = fit(x[tr],y,w,offset[tr],CFG['anchors']['ridge'])
            for key,a in zip(('mu','sd','beta'),model,strict=True):
                coefs[tag+'_'+key] = a
        model = tuple(coefs[tag+'_'+key] for key in ('mu','sd','beta'))
        scores[tag+'_'+view] = score(model,x,offset)
        check(np.isfinite(scores[tag+'_'+view]).all(), 'logits')


def main():
    start = perf_counter()
    setup()
    ident = provenance()
    free(ROOT, 6<<30)
    pc,forecast,events,weights,files = parent()
    DATA.mkdir(exist_ok=True)
    check(not (DATA/'receipt.json').exists(), 'sealed data already present')
    pin(DATA/'identity.json', ident)
    audit = np.load(forecast/'errors.npz',allow_pickle=False)
    prior = np.load(RUNS/pc['control']/pc['anchor'],allow_pickle=False)
    coefs,stats,scores,views = {},{},{},{}
    for view,key in zip(VIEWS,('ids','cids'),strict=True):
        rows,fold,z,e = data(RUNS,pc,view)
        ids = [r['sample_id'] for r in rows]
        check(ids==prior[key].tolist(), 'anchor identity')
        scores[key] = prior[key]
        if view=='clean':
            original = dict(zip(ids,rows,strict=True))
            tr,y,w,real = training(rows,fold,audit)
        validate_view(view,rows,original)
        z,e = z.cuda(),e.cuda()
        delta,matrices,gaps = replay(view,ids,fold,z,e,pc,forecast,events,weights,files,audit,real)
        del z,e
        anchors(view,tr,y,w,matrices,prior,coefs,stats,scores)
        del matrices
        source = RUNS/pc['base']/(view+'.pt')
        raw = torch.load(source,weights_only=True,mmap=True,map_location='cpu')
        check(raw['rows']==rows and sha(source)==SEALS['data/'+source.name], 'seven-channel identity')
        x = torch.empty((len(ids), *CFG['input']['shape']),dtype=torch.float32)
        for i in range(0,len(rows),256):
            x[i:i+256] = assemble(raw['residual'][i:i+256],delta[i:i+256])
        path = DATA/(view+'.pt')
        free(ROOT, x.nbytes+(3<<30))
        pack = dict(rows=rows, values=x, mask=mask(), channels=CFG['input']['channels'])
        atomic(path, lambda f:torch.save(pack,f))
        views[view] = dict(n=len(rows), sha256=sha(path), ids=id_hash(ids), source=SEALS['data/'+source.name],
                           delta=tensor_sha(delta), values=tensor_sha(x), folds=np.bincount(fold).tolist(),
                           max_abs=gaps, pts_checked=len(rows), bytes=path.stat().st_size)
        print('sealed', view, len(rows), views[view]['sha256'],flush=True)
        del raw,x,delta,pack
    for name,items in [('anchors',scores),('coefficients',coefs)]:
        atomic(DATA/(name+'.npz'), lambda f:np.savez(f,**items))
    write(DATA/'receipt.json',dict(**ident, verified=True, views=views, mask=tensor_sha(mask()),
          channels=CFG['input']['channels'], motion=pc['motion_sha'], weights=sha(forecast/'weights.json'),
          parent_anchor=pc['anchor_sha'], fits=stats, anchors=sha(DATA/'anchors.npz'),
          coefficients=sha(DATA/'coefficients.npz'), free_end=free(ROOT), seconds=perf_counter()-start))
    print('complete',sha(DATA/'receipt.json'))


if __name__=='__main__':
    with lock_new(LOCK):
        main()
