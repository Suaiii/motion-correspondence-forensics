"""Frozen ON/OFF encoders and clean-only classifiers with group-paired checks."""
import numpy as np
import torch
import match_pair as pair
import match_predict as deploy
from match_pair import ev, paired, main, b, name, SEEDS, REAL, HELD, SOURCES, free, check, sha, pin, read, lock_new
from match_polarity_input import CFG, DEST, version
from rates import cutoffs
import swap


def load(view,ids,rows,seal):
    batch = {key:[] for key in (*CFG['arms'],'activity')}
    for start in range(0,len(ids),CFG['shard']):
        blob = DEST/view/f'{start}.npz'
        check(sha(blob)==seal['views'][view][str(start)],'extraction digest')
        take = ids[start:start+CFG['shard']]
        with np.load(blob,allow_pickle=False) as pack:
            check(pack['sample_id'].tolist()==take and pack['ancestor_id'].tolist()==[rows[i]['ancestor_id'] for i in take],
                  'view ID mismatch')
            for k,parts in batch.items():
                x = pack[k]
                check(len(x)==len(take) and np.isfinite(x).all(),'alignment')
                parts.append(x)
    store = {k:np.concatenate(p) for k,p in batch.items()}
    check(set(store)==set(CFG['arms'])|{'activity'},'exact arm set')
    return store


def original(view,ids,old):
    p = b.DATA/(view+'.pt')
    data = torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    check([x['sample_id'] for x in data['rows']]==ids,'ordered seven grids')
    weights = read(deploy.WEIGHTS)
    w = np.asarray(weights['weights_bias'])
    xx = np.vstack([deploy.relations(deploy.spikes(x.numpy())/16.) for x in data['residual'].split(64)])
    z = ((xx-weights['mean'])/weights['scale'])@w[:-1]+w[-1]
    check(np.max(np.abs(z-paired.take(old[view],ids)))<1e-8,'base readout')
    return xx


def activity(values,panels):
    stats = {}
    for v,(ix,labels,bins) in panels.items():
        z = values[v]['activity'][ix]
        stats[v] = {k:z[labels==k].astype(float).mean(0).tolist() for k in SOURCES}
    return stats


def run():
    info = version()
    torch.set_num_threads(3)
    seal = read(DEST/'features.json')
    check(seal['verified'] and seal['pixel_exact']==CFG['n'] and all(seal[k]==info[k] for k in
          ('settings','protocol','kernel','decoder','render')) and CFG['resamples']==main.SPEC['resamples'],'sealed study')
    rows,sets,ids,cids,train,target,edges = b.checks.sources()[:7]
    panels = b.panels(rows,sets,ids,cids,edges)
    maps = pair.load_scores('bank4',['D_count'],rows,sets)
    base,features = {},{}
    for view,order in zip(CFG['views'],[ids,cids]):
        check(seal['caches'][view]==sha(b.DATA/(view+'.pt')),'matching cache')
        features[view] = load(view,order,rows,seal)
        base[view] = original(view,order,maps['D_count'])
    summary = {'D_count':read(main.OUT/'bank4/summary.json')['D_count']}
    cal = b.checks.align(ids,sets['calibration'])
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    models = {}
    for arm in CFG['arms']:
        for route in ['only','join']:
            tag = arm+'_'+route
            x,y = [features[v][arm] if route=='only' else np.column_stack((base[v],features[v][arm]))
                   for v in CFG['views']]
            model,fit = b.fit(x[train],target)
            fit['gradient'] = b.verify_fit(x[train],target,model)
            q = summary[tag] = dict(fit=fit,dim=x.shape[1])
            models[tag] = [p.tolist() for p in model]
            maps[tag] = {}
            for v,design,order in zip(CFG['views'],[x,y],[ids,cids]):
                z = b.score(design,model)
                pred[tag+'_'+v] = z
                maps[tag][v] = dict(zip(order,z,strict=True))
                if v=='clean':
                    cuts = cutoffs(z[cal])
                ix,labels,bins = panels[v]
                q[v] = b.report(z[ix],labels,bins,cuts)
            print(tag,[[round(q[v][k],4) for k in ('recall','eq','auc','fpr','low')] for v in CFG['views']],flush=True)
    top = CFG['main']
    pairs = [(top,k) for k in maps if k.endswith('_join') and k!=top]+[(top,'D_count')]
    pairs += [('D_only',k) for k in maps if k.endswith('_only') and k!='D_only']
    estimates = pair.trim(ev.intervals({k:pair.combine(t) for k,t in maps.items()},ev.resampling(rows,sets,CFG['rng']),
                  {a+'-'+c:{a:1,c:-1} for a,c in pairs}),[])
    labels = panels['crf32'][1]
    dec = {k:ev.decisions(x,sets,labels) for k,x in maps.items()}
    errors = {k:ev.paired_errors(dec[top],x,labels) for k,x in dec.items()}
    for key in maps:
        check(all(abs(estimates[key][v][k]['point']-summary[key][v][k])<1e-12
                  for v in CFG['views'] for k in ('recall','fpr')),'point reconstruction')
    rules = CFG['selection']
    q = summary[top]
    ref = summary['D_count']
    def gap(v,m):
        return q[v][m]-ref[v][m]
    contrast = estimates[top+'-D_count']['crf32']['recall']
    gates = dict(crf=gap('crf32','recall')>=rules['min_crf_gain'],clean=gap('clean','recall')>=rules['min_clean_gain'],
        equal=gap('crf32','eq')>0,fpr=max(q[v]['fpr'] for v in CFG['views'])<=rules['max_fpr'],
        excess=max(gap(v,'fpr') for v in CFG['views'])<=rules['max_extra_fpr']+1e-12,
        low=gap('clean','low')<=rules['max_clean_low_delta'],recalibrated=contrast['recalibrated'][0]>0,
        sources=sum(z>0 for z in contrast['source'].values())>=rules['positive_sources'],
        leave_out=min(contrast['without_source'].values())>0)
    files = {'scores':swap.save(DEST/'scores.npz',pred)}
    for key,obj in dict(summary=summary,models=models,activity=activity(features,panels),
                        estimates=estimates,errors=errors).items():
        path = DEST/(key+'.json')
        pin(path,obj)
        files[key] = sha(path)
    check(version()==info,'version')
    pin(DEST/'receipt.json',dict(**info,verified=True,task=CFG['run'],features=sha(DEST/'features.json'),
        files=files,tests=gates,rng=CFG['rng'],resamples=CFG['resamples']))
    print('verified',sha(DEST/'receipt.json'),gates)


if __name__=='__main__':
    free(DEST,256<<20)
    with lock_new(DEST/'fit.lock'):
        run()
