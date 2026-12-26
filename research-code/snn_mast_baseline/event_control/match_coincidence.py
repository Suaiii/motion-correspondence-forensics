"""Read co-occurring activity bands of fixed spike counts, with matched controls."""
import time
import numpy as np
import torch
import match_align as align
from score import weighted_hits, weighted_moments
from match_align import (b, bal, pair, tr, ev, checks, main, paired, sha, check,
                         read, pin, free, DATA, swap, lock_new)

CFG = read(main.DOC/'coincidence.json')
OUT = main.OUT/CFG['run']


def band_features(z):
    n = CFG['slots']
    bands = (n*z[:,2:].flatten(3).unsqueeze(3)-z.new_tensor(range(n)).view(1,1,1,n,1)).clamp(0,1)
    check(torch.allclose(bands.mean(3),z[:,2:].flatten(3),atol=1e-14,rtol=0),'counts')
    centered = (bands-bands.mean(-1,keepdim=True)).flatten(2,3)
    pixel,patch = centered.split((5*n,2*n),2)
    out = []
    for lag in CFG['lags']:
        start = max(-lag,0)
        end = 6-max(lag,0)
        out.append(tr.moments(pixel[:,start:end],patch[:,start+lag:end+lag]))
    return torch.cat(out,1)


def transform(pack,ids,mode):
    check(ids==[row['sample_id'] for row in pack['rows']],'order')
    delta = align.offsets(ids,CFG['salt'])
    out = np.empty((len(ids),3208))
    for i in range(0,len(ids),80):
        ix = slice(i,i+80)
        z = tr.levels(pack['residual'][ix].double(),mode)
        out[ix] = torch.cat((align.trace(z),band_features(z),
                             band_features(align.shift(z,delta[ix]))),1).numpy()
    return out


def draws(model,sem,design):
    groups,counts,seeds,cal,weights = design
    w = np.vstack((np.ones((1,len(cal)),np.uint8),weights))
    x = paired.take(model['clean'],cal)
    y = paired.take(sem['clean'],cal) if sem is not None else np.zeros_like(x)
    ratio = (weighted_moments(x,w)[1]/weighted_moments(y,w)[1]
             if sem is not None else np.zeros(len(w)))
    thresholds = np.empty((len(w),2))
    for first in range(0,len(w),128):
        ix = slice(first,first+128)
        z = x[None,:]+ratio[ix,None]*y[None,:]
        rank = np.argsort(-z,axis=1)
        mass = np.take_along_axis(w[ix],rank,axis=1).cumsum(axis=1,dtype=np.uint16)
        for i,r in enumerate(CFG['ranks']):
            j = rank[np.arange(len(rank)),(mass>=r).argmax(1)]
            thresholds[ix,i] = z[np.arange(len(j)),j]
    check(np.all(thresholds[:,0]<=thresholds[:,1]),'cutoffs')
    result = np.empty((2,2,len(w),2,1,len(groups)))
    for j,v in enumerate(CFG['views']):
        for k,(g,ids) in enumerate(groups.items()):
            t = paired.take(model[v],ids)
            a = paired.take(sem[v],ids) if sem is not None else np.zeros_like(t)
            for i in range(2):
                result[i,j,:,:,0,k] = weighted_hits(a,t,counts[g],ratio,thresholds[:,i])
    return result


def contrasts():
    formula = {}
    for mode in CFG['encoders']:
        key = mode+'_cross'
        for head in ['base','shift','same','lag']:
            formula[key+'-'+head] = {key:1,mode+'_'+head:-1}
        formula['mix_'+key+'-base'] = {'mix_'+key:1,'mix_'+mode+'_base':-1}
        formula['mix_'+key+'-semantic'] = {'mix_'+key:1,'semantic':-1}
    for ref in ['F','Z']:
        for prefix in ['','mix_']:
            p,q = [prefix+m+'_cross' for m in ['D',ref]]
            formula[p+'-'+q] = {p:1,q:-1}
            formula[p+'-lift-'+ref] = {p:1,q:-1,prefix+'D_base':-1,prefix+ref+'_base':1}
    return formula


def assess(books,sem,table,design):
    groups,_,seeds,_,_ = design
    samples = {}
    for k,q in books.items():
        samples[k] = draws(q,None,design)
        if k.endswith(('_base','_cross')):
            samples['mix_'+k] = draws(q,sem,design)
        print('paired',k,flush=True)
    samples['semantic'] = draws(sem,None,design)
    out = {}
    for idx,suffix in enumerate(['','1']):
        stats = {}
        for k,spec in {**{k:{k:1} for k in samples},**contrasts()}.items():
            clean,crf = sum(samples[t][idx]*w for t,w in spec.items())
            stats[k] = {}
            for v,arr in [('clean',clean),('crf32',crf),('crf32_minus_clean',crf-clean)]:
                blocks = np.broadcast_to(arr,(*arr.shape[:2],len(ev.SEEDS),arr.shape[-1]))
                stats[k][v] = ev.summarize(blocks,seeds,groups)
            if k in table:
                check(all(abs(table[k][v][m+suffix]-stats[k][v][m]['point'])<1e-12
                          for m in ('recall','fpr') for v in CFG['views']),'direct '+k)
        out['estimates'+(suffix or '5')] = pair.trim(stats,[])
    return out


def screen(table,ci):
    p,q = 'D_cross','D_base'
    tests = {}
    for prefix in ['','mix_']:
        candidate,base = table[prefix+p],table[prefix+q]
        row = tests[prefix+p] = {}
        for i,suffix in enumerate(['','1']):
            fpr = 'fpr'+suffix
            row[fpr] = all(candidate[v][fpr]<=CFG['limit'][i]+1e-12 and
                           candidate[v][fpr]-base[v][fpr]<=CFG['excess'][i]+1e-12 for v in CFG['views'])
        metrics = ['recall','recall1'] if prefix else ['recall','eq']
        row['retain'] = all(candidate[v][m]-base[v][m]>=CFG['margin']-1e-12
                            for m in metrics for v in CFG['views'])
    gains = ci['estimates1']['D_cross-base']['crf32']['recall']
    tests[p].update(low=table[p]['clean']['low']<=table[q]['clean']['low'],
                    gains=gains['point']>=CFG['min_gain'],frozen=gains['frozen'][0]>0,
                    recal=gains['recalibrated'][0]>0,leave=min(gains['without_source'].values())>0)
    top,ref = table['mix_D_cross'],table['semantic']
    g = ci['estimates5']['mix_D_cross-semantic']['crf32']['recall']
    tests['fusion'] = dict(gains=g['point']>=.02,recal=g['recalibrated'][0]>0,
             clean=top['clean']['recall']>=ref['clean']['recall']-.01,
             low=top['clean']['low']<=ref['clean']['low'],eq=top['crf32']['eq']>ref['crf32']['eq'],
             excess=all(top[v]['fpr']<=ref[v]['fpr']+.005+1e-12 for v in CFG['views']))
    return tests


def run():
    start = time.monotonic()
    ver = main.version()
    torch.set_num_threads(3)
    check(sha(align.OUT/'receipt.json')==CFG['align'] and CFG['resamples']==main.SPEC['resamples']
          and CFG['ranks']==[51,11] and CFG['salt']==align.CFG['offset_salts'][0],'settings')
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    views = dict(zip(CFG['views'],[ids,cids]))
    pack = {key:torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
            for key in views}
    refs,seals = paired.load_refs(rows,pack['clean'],sets,ev.VIEWS)
    sem = {v:refs[v]['semantic'] for v in views}
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {k:t[1:] for k,t in panels.items()}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    w,weight_check = bal.weights(target,bins,CFG['weight'])
    anchors = pair.load_scores(bal.CFG['run'],[k+'_trace_rare' for k in CFG['encoders']],rows,sets)
    books,models,table,errors = {},{},dict(semantic=pair.describe(sem,sets,info)),{}
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    cols = dict(base=np.r_[:1288],cross=np.r_[:2248],shift=np.r_[:1288,2248:3208],
                same=np.r_[:1608],lag=np.r_[:1288,1608:2248])
    for arm in CFG['encoders']:
        raw = {v:transform(pack[v],order,arm) for v,order in views.items()}
        for h in CFG['heads']:
            tag = arm+'_'+h
            x = {v:np.ascontiguousarray(raw[v][:,cols[h]]) for v in views}
            model,log = bal.solve(x['clean'][train],target,w)
            models[tag] = [t.tolist() for t in model]
            book = books[tag] = {}
            for v,order in views.items():
                scores = pred[tag+'_'+v] = b.score(x[v],model)
                book[v] = dict(zip(order,scores,strict=True))
                if h=='base':
                    ref = paired.take(anchors[arm+'_trace_rare'][v],order)
                    errors[tag+'_'+v] = float(np.abs(scores-ref).max())
                    check(errors[tag+'_'+v]<1e-8,'base')
            row = table[tag] = dict(**pair.describe(book,sets,info),fit=log)
            if h in ('base','cross'):
                mix = bal.fusion.combined(sem,book,sets['calibration'])
                table['mix_'+tag] = pair.describe(mix,sets,info)
            print(tag,[[round(row[v][m],4) for m in ('recall','eq','fpr','low','recall1','fpr1')]
                       for v in views],flush=True)
            del x
        del raw
    ci = assess(books,sem,table,ev.resampling(rows,sets,CFG['rng']))
    tests = screen(table,ci)
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,out in dict(summary=table,models=models,**ci).items():
        path = OUT/(key+'.json')
        pin(path,out)
        files[key] = sha(path)
    check(ver==main.version() and len(errors)==6 and len(table)==22,'release')
    pin(OUT/'receipt.json',dict(**ver,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'COINCIDENCE.md'),settings=sha(main.DOC/'coincidence.json'),seals=seals,
        align=CFG['align'],weights=weight_check,anchors=errors,elapsed_s=time.monotonic()-start,
        free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,256<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
