"""Precision x error feedback x readout at fixed training costs, clean clips only."""
import time
import numpy as np
import torch
import match_balance as bal
from match_balance import (b, tr, pair, ev, checks, main, paired, sha, check, read,
                           pin, free, DATA, swap, lock_new)

CFG = read(main.DOC/'factor.json')
OUT = main.OUT/CFG['run']


def write(a,cap,carry):
    if cap == 0:
        return a
    err = 0.
    pulse = []
    for current in (cap*a).unbind(1):
        u = current + carry*err
        n = torch.floor(u+.5).clamp(0,cap)
        err = u-n
        pulse.append(n/cap)
    return torch.stack(pulse,1)


def extract(sample,cap,carry):
    x = sample.double()
    a = x/(1+x)
    s = write(a,cap,carry)
    check(not torch.count_nonzero(s[:,0]) and not torch.count_nonzero(s[:,1,[4,6]]),'padding')
    v = s.flatten(3)
    d = v-v.mean(3,keepdim=True)
    unit = (v.var(3,keepdim=True,unbiased=False)+.02**2).sqrt()
    full = torch.cat([b.extract(s)[1],b.extract((v/unit).view_as(s))[1][:,112:],
                      tr.history(d[:,2:]),tr.history((d/unit)[:,2:])],1)
    error = s[:,2:]-a[:,2:]
    stats = torch.stack([error.abs().mean((1,3,4)),error.mean(1).abs().mean((2,3)),
                         (s[:,2:]!=0).double().mean((1,3,4))],1)
    return full.numpy(),stats.numpy()


def transform(pack,order,params,subset):
    check(order==[r['sample_id'] for r in pack['rows']],'cache order')
    x,stats = zip(*(extract(raw,*params) for raw in pack['residual'].split(96)))
    y = np.vstack(x)
    check(y.shape==(len(order),1288) and np.isfinite(y).all(),'features')
    a = np.vstack(stats)[subset].mean(0)
    return y,dict(zip(['mae','window_mae','nonzero'],a.tolist()))


def formulas():
    contrasts = {}
    def delta(a,c,head):
        return {a+'_'+head:1,c+'_'+head:-1}
    for h in CFG['heads']:
        for a,c in [('D17','Z17'),('D5','Z5'),('D17','D5'),('Z17','Z5'),('D17','F'),('D5','F')]:
            contrasts[f'{a}-{c}_{h}'] = delta(a,c,h)
        contrasts['carry_by_precision_'+h] = {**delta('D5','Z5',h),**delta('Z17','D17',h)}
    for a,c in [('trace','count'),('count','rate')]:
        for enc in CFG['encoders']:
            contrasts[f'{enc}_{a}-{c}'] = {enc+'_'+a:1,enc+'_'+c:-1}
        for enc in ['D5','D17']:
            for ref in ['Z'+enc[1:],'F']:
                contrasts[f'{enc}-{ref}_{a}-{c}'] = {**delta(enc,ref,a),**delta(ref,enc,c)}
    return contrasts


def run():
    start = time.monotonic()
    ver = main.version()
    torch.set_num_threads(3)
    check(sha(bal.OUT/'receipt.json')==CFG['balance'] and
          CFG['rank']==bal.CFG['rank']==51 and CFG['resamples']==main.SPEC['resamples'],'sealed protocol')
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    pack = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True) for key in CFG['views']]
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {k:t[1:] for k,t in panels.items()}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    w,weight_check = bal.weights(target,bins,CFG['weight'])
    anchors = pair.load_scores(bal.CFG['run'],[f'{a}_{h}_rare' for a in 'DZF' for h in ['count','trace']],rows,sets)
    books,models,table,diag,errors = {},{},{},{},{}
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    for enc,params in CFG['encoders'].items():
        diag[enc] = {}
        arrays = {}
        for view,order,raw in zip(CFG['views'],[ids,cids],pack,strict=True):
            arrays[view],diag[enc][view] = transform(raw,order,params,panels[view][0])
        for h,width in CFG['heads'].items():
            key = enc+'_'+h
            model,fit = bal.solve(np.ascontiguousarray(arrays['clean'][train,:width]),target,w)
            models[key] = [x.tolist() for x in model]
            scores = {}
            for v,order in zip(CFG['views'],[ids,cids]):
                z = pred[key+'_'+v] = b.score(np.ascontiguousarray(arrays[v][:,:width]),model)
                scores[v] = dict(zip(order,z,strict=True))
                if enc in ('D17','Z17','F') and h!='rate':
                    anchor = paired.take(anchors[enc[0]+'_'+h+'_rare'][v],order)
                    err = errors[key+'_'+v] = float(np.max(abs(z-anchor)))
                    check(err<1e-8,'anchor '+key)
            books[key] = pair.combine(scores)
            row = table[key] = dict(**pair.describe(scores,sets,info),fit=fit)
            print(key,[[round(row[v][m],4) for m in ('recall','fpr','eq','low','recall1')]
                       for v in CFG['views']],flush=True)
        del arrays
    compare = formulas()
    design = ev.resampling(rows,sets,CFG['rng'])
    ci = pair.trim(ev.intervals(books,design,compare),[])
    delta = {k:{v:{m:sum(table[a][v][m]*scale for a,scale in spec.items()) for m in ev.METRICS}
                for v in CFG['views']} for k,spec in compare.items()}
    for key,stats in {**table,**delta}.items():
        check(all(abs(ci[key][v][m]['point']-stats[v][m])<1e-12
                  for v in CFG['views'] for m in ('recall','fpr')),'paired estimate')
    tests = {}
    for key in (CFG['primary'],'D5-Z5_trace'):
        q = ci[key]['crf32']['recall']
        tests[key] = dict(frozen=q['frozen'][0]>0,recal=q['recalibrated'][0]>0,
                          eq=delta[key]['crf32']['eq']>0,leave=min(q['without_source'].values())>0)
    tests['fpr'] = {v:table['D5_trace'][v]['fpr']<=CFG['limit'] and
                     delta['D5-Z5_trace'][v]['fpr']<=CFG['excess']+1e-12 for v in CFG['views']}
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,out in dict(summary=table,models=models,errors=diag,estimates=ci,changes=delta).items():
        path = OUT/(key+'.json')
        pin(path,out)
        files[key] = sha(path)
    check(ver==main.version() and len(errors)==12 and len(table)==15,'release')
    pin(OUT/'receipt.json',dict(**ver,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'FACTOR.md'),settings=sha(main.DOC/'factor.json'),
        balance=CFG['balance'],weights=weight_check,anchors=errors,elapsed_s=time.monotonic()-start,
        free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,128<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
