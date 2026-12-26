"""Compare signed innovations with fixed precision readout and full-cost cold start."""
import time
import numpy as np
import torch
import match_innovation as pulse
from match_align import (fac, b, bal, pair, trace, ev, checks, main, paired, sha, check,
                         read, pin, free, DATA, swap, lock_new)

CFG = read(main.DOC/'predict.json')
OUT = main.OUT/CFG['run']


def usage(values,integer=True):
    mag = values.abs()
    fields = [(mag>0).double(),mag]
    if integer:
        fields.append((mag/CFG['pack']).ceil())
    # Columns count all 47 valid channel-times, including all seven cold starts.
    def count(x):
        total = x.sum((1,2,3,4))
        first = x[:,1].sum((1,2,3))+x[:,2,[4,6]].sum((1,2,3))
        return torch.stack((total,first,total-first),1)
    return torch.stack([count(x) for x in fields],2).numpy()


def accounting(code,base,index):
    c = code[index]
    denominator = np.asarray([47,7,40])*196
    result = {}
    for i,p in enumerate(('all','initial','later')):
        row = result[p] = {}
        names = ('nonzero','units','packets') if c.shape[2]==3 else ('nonzero','magnitude')
        for j,name in enumerate(names):
            y = c[:,i,j]
            item = row[name] = dict(total=float(y.sum()),per_slot=float(y.mean()/denominator[i]))
            if base is not None:
                x = base[index,i,j]
                item.update(relative_reduction=float(1-y.sum()/x.sum()),
                    fewer=int((y<x).sum()),higher=int((y>x).sum()),n=len(x),
                    count_saved_quantiles=np.percentile(x-y,[5,50,95]).tolist())
    return result


def transform(pack,order,mode,panel):
    check(order==[r['sample_id'] for r in pack['rows']],'order')
    values,stats,base = [],[],[]
    err = 0.
    for batch in pack['residual'].split(96):
        raw = batch.double()
        d = pulse.transmit(raw,mode)
        z = pulse.receive(d,mode)
        check(not d[:,0].count_nonzero() and not d[:,1,[4,6]].count_nonzero(),'padding')
        if mode!='F':
            check(torch.equal(d,d.round()),'integrality')
        if mode in ('P9','S9','Z9'):
            check(torch.isin(d,raw.new_tensor(CFG['alphabet'])).all(),'symbols')
        if mode in ('A9','E'):
            cap = 8 if mode=='A9' else 16
            ref = fac.write(raw/(1+raw),cap,.5)
            check(torch.equal(ref,z),'decoder')
            if mode=='E':
                base.append(usage(16*ref))
        err = max(err,float((d.abs().max())))
        stats.append(usage(d,mode!='F'))
        values.append(trace(z).numpy())
    stat = np.vstack(stats)
    reference = np.vstack(base) if base else None
    info = dict(cost=accounting(stat,reference,panel),max_abs=err)
    if mode=='E':
        info['full'] = accounting(reference,None,panel)
        info['exact_sites'] = len(order)*8*7*196
    return np.vstack(values),info


def screen(table,cost,ci):
    tests = {}
    for v in CFG['views']:
        ref = table['E'][v]
        p = table['P9'][v]
        saved = cost['E'][v]['cost']['all']
        tests[v] = dict(saving=saved['units']['relative_reduction']>=CFG['min_spikes_saved'],
            active=saved['nonzero']['relative_reduction']>=CFG['min_active_saved'],
            recall=p['recall']-ref['recall']>=CFG['margin'],
            eq=p['eq']-ref['eq']>=CFG['margin'],
            fpr=p['fpr']<=CFG['limit'] and p['fpr']-ref['fpr']<=CFG['excess']+1e-12)
    tests['clean']['low'] = table['P9']['clean']['low']<=table['E']['clean']['low']
    tests['crf32']['sparse'] = cost['P9']['crf32']['cost']['all']['nonzero']['total']<=(
        cost['E']['crf32']['cost']['all']['nonzero']['total'])
    for k in ('A9','S9'):
        u = ci['P9-'+k]['crf32']['recall']
        tests[k] = dict(eq=table['P9']['crf32']['eq']>table[k]['crf32']['eq'],
                        fixed=u['point']>0,frozen=u['frozen'][0]>0,recal=u['recalibrated'][0]>0)
    return tests


def run():
    start = time.monotonic()
    version = main.version()
    torch.set_num_threads(3)
    check(sha(fac.OUT/'receipt.json')==CFG['factor'] and CFG['resamples']==main.SPEC['resamples']
          and (CFG['cap'],CFG['start'],CFG['rank'],CFG['leak'])==(16,8,51,.5),'prerequisites')
    check(sha(bal.OUT/'receipt.json')==fac.CFG['balance'] and
          sha(bal.OUT/'models.json')==read(bal.OUT/'receipt.json')['files']['models'],'frozen model')
    frozen = read(bal.OUT/'models.json')['D_trace_rare']
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    views = dict(zip(CFG['views'],[ids,cids]))
    pack = {key:torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
            for key in views}
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {k:t[1:] for k,t in panels.items()}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    w,weight_check = bal.weights(target,bins,CFG['weight'])
    ref = pair.load_scores(fac.CFG['run'],['D17_trace'],rows,sets)['D17_trace']
    books,models,table,errors,cost = {},{},{},{},{}
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    cal = checks.align(ids,sets['calibration'])
    cuts = b.cutoffs(paired.take(ref['clean'],sets['calibration']))
    for mode in CFG['encoders']:
        arrays = {}
        cost[mode] = {}
        for view,order in views.items():
            arrays[view],cost[mode][view] = transform(pack[view],order,mode,panels[view][0])
        if mode=='E':
            model = [np.asarray(z) for z in frozen]
            log = dict(frozen='D_trace_rare')
        else:
            model,log = bal.solve(arrays['clean'][train],target,w)
        models[mode] = [z.tolist() for z in model]
        data = {}
        for view,order in views.items():
            z = pred[mode+'_'+view] = b.score(arrays[view],model)
            data[view] = dict(zip(order,z,strict=True))
            if mode=='E':
                ref_z = paired.take(ref[view],order)
                ref_cuts = b.cutoffs(pred['E_clean'][cal])
                gap = float(np.max(abs(ref_z-z)))
                flips = [int(np.count_nonzero((z>c)!=(ref_z>r))) for c,r in zip(ref_cuts,cuts)]
                errors[view] = dict(max_abs=gap,n=len(order),flips=flips)
                check(gap<1e-8 and sum(flips)==0,'frozen decision')
        books[mode] = data
        row = table[mode] = dict(**pair.describe(data,sets,info),fit=log)
        print(mode,[[round(row[v][m],4) for m in ('recall','eq','fpr','low')] for v in views],flush=True)
        del arrays
    contrasts = [(CFG['primary'],k) for k in books if k!=CFG['primary']]
    ci = bal.intervals(books,ev.resampling(rows,sets,CFG['rng']),'E',contrasts)
    for k in books:
        check(all(abs(ci[k][v][m]['point']-table[k][v][m])<1e-12
                  for v in views for m in ('fpr','recall')),'paired reconstruction')
    tests = screen(table,cost,ci)
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,out in dict(summary=table,models=models,estimates=ci,usage=cost).items():
        path = OUT/(key+'.json')
        pin(path,out)
        files[key] = sha(path)
    check(version==main.version() and len(errors)==2 and len(table)==6,'release')
    pin(OUT/'receipt.json',dict(**version,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'PREDICT.md'),settings=sha(main.DOC/'predict.json'),
        factor=CFG['factor'],weights=weight_check,anchors=errors,elapsed_s=time.monotonic()-start,
        free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,256<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
