"""Fit spatial misalignment controls while preserving within-family relations exactly."""
import hashlib
import time
import torch
import numpy as np
import match_factor as fac
from match_factor import (b, bal, tr, pair, ev, checks, main, paired, sha, check,
                           read, pin, free, DATA, swap, lock_new)

CFG = read(main.DOC/'align.json')
OUT = main.OUT/CFG['run']


def masks():
    # [8 times x (7 means,7 deviations)], then 12 x (mean,sd) x 7 x 7.
    ids = np.arange(7)
    source = np.r_[np.tile(ids,16),np.tile(np.repeat(ids,7),24)]
    target = np.r_[np.tile(ids,16),np.tile(ids,24*7)]
    result = {}
    for key in CFG['sets']:
        channels = [i for k in key for i in CFG['groups'][k]]
        use = np.isin(source,channels)&np.isin(target,channels)
        check(use.sum()==16*len(channels)+24*len(channels)**2,'layout')
        result[key] = use
    result['block'] = result['RP']|result['X']
    check(result['RPX'].all() and result['block'].sum()==808,'masked width')
    return result


def offsets(ids,salt):
    def index(i):
        key = hashlib.sha256((salt+':'+i).encode()).digest()
        return [int.from_bytes(key[k:k+4],'big')%CFG['offset_n']+CFG['offset_min'] for k in (0,4)]
    return torch.tensor([index(s) for s in ids])


def shift(s,delta):
    grid = torch.arange(14)[None,:]
    y = (grid-delta[:,:1])%14
    x = (grid-delta[:,1:])%14
    loc = (y[:,:,None]*14+x[:,None,:]).flatten(1)
    z = s[:,:,5:].flatten(3)
    q = z.gather(3,loc[:,None,None].expand_as(z))
    return torch.cat((s[:,:,:5],q.reshape_as(s[:,:,5:])),2)


def trace(s):
    v = s.flatten(3)
    d = v-v.mean(3,keepdim=True)
    unit = (v.var(3,keepdim=True,unbiased=False)+.02**2).sqrt()
    return torch.cat((b.extract(s)[1],b.extract((v/unit).view_as(s))[1][:,112:],
                      tr.history(d[:,2:]),tr.history((d/unit)[:,2:])),1)


def transform(pack,order,params,block):
    check(order==[r['sample_id'] for r in pack['rows']],'order')
    offsets_by_salt = [offsets(order,salt) for salt in CFG['offset_salts']]
    all_rows = np.empty((len(order),1288))
    displaced = np.empty((len(offsets_by_salt),len(order),int((~block).sum())))
    for start in range(0,len(order),96):
        ix = slice(start,start+96)
        raw = pack['residual'][ix].double()
        s = fac.write(raw/(1+raw),*params)
        all_rows[ix] = trace(s).numpy()
        for i,off in enumerate(offsets_by_salt):
            altered = shift(s,off[ix])
            if start==0:
                check(torch.equal(shift(altered,-off[ix]),s),'inverse shift')
            displaced[i,ix] = trace(altered).numpy()[:,~block]
    return all_rows,displaced


def formulas():
    compare = {}
    n = len(CFG['offset_salts'])
    for enc in CFG['encoders']:
        stem = enc+'_'
        top = stem+'RPX'
        for group in ['RP','RX','PX','block']:
            compare[top+'-'+group] = {top:1,stem+group:-1}
        for task in ('shift','replay'):
            compare[top+'-'+task] = {top:1,**{stem+task+str(i):-1/n for i in range(n)}}
    for k in ('shift','block'):
        compare['interaction_'+k] = {**compare['D17_RPX-'+k],
                                     **{h:-w for h,w in compare['F_RPX-'+k].items()}}
    return compare


def screen(ci,table,changes):
    tag = CFG['primary']
    recall = ci[tag]['crf32']['recall']
    altered = [table[f'D17_shift{i}']['crf32'] for i in range(len(CFG['offset_salts']))]
    top = table['D17_RPX']
    return dict(clean=changes[tag]['clean']['recall']>=CFG['clean_min'],
                crf=changes[tag]['crf32']['recall']>=CFG['crf_min'],
                eq=changes[tag]['crf32']['eq']>0,
                offsets=all(top['crf32']['recall']>d['recall'] for d in altered),
                leave=min(recall['without_source'].values())>0,
                frozen=recall['frozen'][0]>0,recal=recall['recalibrated'][0]>0,
                fpr=all(top[v]['fpr']<=CFG['limit'] and
                        changes[tag][v]['fpr']<=CFG['excess']+1e-12 for v in CFG['views']))


def run():
    start = time.monotonic()
    ver = main.version()
    torch.set_num_threads(3)
    check(sha(fac.OUT/'receipt.json')==CFG['factor'] and
          CFG['rank']==bal.CFG['rank']==51 and CFG['resamples']==main.SPEC['resamples'],'settings')
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    views = dict(zip(CFG['views'],[ids,cids]))
    pack = {key:torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
            for key in views}
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {k:t[1:] for k,t in panels.items()}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    w,weight_check = bal.weights(target,bins,CFG['weight'])
    anchors = pair.load_scores(fac.CFG['run'],[k+'_trace' for k in CFG['encoders']],rows,sets)
    cal = checks.align(ids,sets['calibration'])
    subset = masks()
    block = subset['block']
    books,models,table,errors = {},{},{},{}
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    compare = formulas()
    for enc in CFG['encoders']:
        full,other = {},{}
        for view,order in views.items():
            full[view],other[view] = transform(pack[view],order,fac.CFG['encoders'][enc],block)
        def fit(tag,arrays,replay=False):
            key = enc+'_'+tag
            if replay:
                model = [np.asarray(z) for z in models[enc+'_RPX']]
                log = dict(frozen=enc+'_RPX')
            else:
                model,log = bal.solve(arrays['clean'][train],target,w)
                models[key] = [z.tolist() for z in model]
            data = {}
            for v,order in views.items():
                z = b.score(arrays[v],model)
                if tag=='RPX':
                    anchor = paired.take(anchors[enc+'_trace'][v],order)
                    errors[key+'_'+v] = float(np.abs(z-anchor).max())
                    check(errors[key+'_'+v]<1e-8,'RPX release')
                scores = z.copy()
                if replay and v=='clean':
                    scores[cal] = pred[enc+'_RPX_clean'][cal]
                pred[key+'_'+v] = scores
                data[v] = dict(zip(order,scores,strict=True))
            if any(key in spec for spec in compare.values()):
                books[key] = pair.combine(data)
            row = table[key] = dict(**pair.describe(data,sets,info),fit=log,width=arrays['clean'].shape[1])
            print(key,[[round(row[v][m],4) for m in ('recall','eq','fpr','low')] for v in views],flush=True)
        for k,mask in subset.items():
            fit(k,{v:np.ascontiguousarray(x[:,mask]) for v,x in full.items()})
        for i in range(len(CFG['offset_salts'])):
            for v,arr in full.items():
                arr[:,~block] = other[v][i]
            fit('shift'+str(i),full)
            fit('replay'+str(i),full,True)
        del full,other
    design = ev.resampling(rows,sets,CFG['rng'])
    ci = pair.trim(ev.intervals(books,design,compare),[])
    delta = {k:{v:{m:sum(table[a][v][m]*scale for a,scale in spec.items()) for m in ev.METRICS}
                for v in views} for k,spec in compare.items()}
    for key,stats in {**table,**delta}.items():
        if key in ci:
            check(all(abs(ci[key][v][m]['point']-stats[v][m])<1e-12
                      for v in views for m in ('recall','fpr')),'paired estimate')
    tests = screen(ci,table,delta)
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,out in dict(summary=table,models=models,estimates=ci,changes=delta).items():
        path = OUT/(key+'.json')
        pin(path,out)
        files[key] = sha(path)
    check(ver==main.version() and len(errors)==4 and len(table)==28,'release')
    pin(OUT/'receipt.json',dict(**ver,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'ALIGN.md'),settings=sha(main.DOC/'align.json'),
        factor=CFG['factor'],weights=weight_check,anchors=errors,elapsed_s=time.monotonic()-start,
        free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,256<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
