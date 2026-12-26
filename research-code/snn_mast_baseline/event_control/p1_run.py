"""Locked P1 reallocation study. Run from a sealed archive on the original host."""
import os
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3",
                  OMP_NUM_THREADS="3", NUMEXPR_NUM_THREADS="1")
import numpy as np
import torch

import match_coincidence as co
import p1_check
from match_coincidence import (align, b, bal, ev, main, pair, paired, checks, check, DATA,
                               lock_new, free, pin, read, sha, swap)
from p1_write import compete, audit

DOC = main.REPO/'research/records/2026-12-26-snn-event-next/p1'
CFG = read(DOC/'run.json')
OUT = main.ROOT.parent/CFG['run']/'p1'


def design_check():
    ver = main.version()
    check(CFG['source'] == main.ROOT.name and sha(bal.OUT/'receipt.json') == CFG['anchor'],
          'old estimate release')
    check(CFG['views'] == co.CFG['views'] and CFG['ranks'] == co.CFG['ranks'] == [51,11]
          and CFG['resamples'] == main.SPEC['resamples'] == 4000 and
          CFG['weight'] == 'rare' and CFG['lambda'] == bal.CFG['lambda'] == .001 and
          (CFG['pool'], CFG['cap'], CFG['complete_from'], CFG['features']) == (2, 16, 2, 1288),
          'protocol drift')
    return dict(commit=ver['commit'], archive=ver['archive'], run=CFG['run'], task='p1',
                plan=sha(DOC/'PLAN.md'), config=sha(DOC/'run.json'), parent=CFG['anchor'])


def usage_summary(totals, select):
    batch = {k: np.concatenate(v, axis=0)[select] for k,v in totals.items()}
    metrics = {k: float(v.sum()) for k,v in batch.items()}
    metrics.update(n=len(batch['units']), unmodified=int((batch['moved'].sum(1)==0).sum()),
                   moved_share=metrics['moved']/metrics['units'],
                   active_pool_share=metrics['changed']/(len(batch['units'])*6*7*49),
                   units_by_time=batch['units'].sum(0).tolist(),
                   moved_by_time=batch['moved'].sum(0).tolist())
    return metrics


def transform(pack, ids, params, offset, development):
    check(ids == [r['sample_id'] for r in pack['rows']], 'tensor order')
    x = np.empty((len(ids), CFG['features']))
    totals = {}
    integer = params[0] != 0
    for i in range(0, len(ids), 96):
        ix = slice(i,i+96)
        a = pack['residual'][ix].double()
        q = 16*align.fac.write(a/(1+a), *params)
        emitted = compete(q, offset, integer)
        for k,val in audit(q,emitted,integer).items():
            totals.setdefault(k, []).append(val.numpy())
        x[ix] = align.trace(emitted/16).numpy()
    check(np.isfinite(x).all(), 'nonfinite features')
    stats = usage_summary(totals, development)
    check(stats['moved_by_time'][:2] == [0,0] and (stats['moved']==0)==(offset is None),
          'untouched prefix or inactive competition')
    return x, stats


def comparisons():
    out = {}
    for prefix in ('','mix_'):
        for enc in CFG['encoders']:
            a = prefix+enc+'R'
            for route in ('I','S'):
                other = prefix+enc+route
                out[a+'-'+other] = {a:1, other:-1}
        for m,n in ('DF','DZ','ZF'):
            x,y = prefix+m, prefix+n
            out[prefix+'lift_'+m+n] = {x+'R':1,x+'I':-1,y+'R':-1,y+'I':1}
            out[x+'R-'+y+'R'] = {x+'R':1,y+'R':-1}
        out[prefix+'position_DF'] = {prefix+'DR':1,prefix+'DS':-1,prefix+'FR':-1,prefix+'FS':1}
    for key in ['mix_DR','mix_DI','mix_FR']:
        out[key+'-semantic'] = {key:1, 'semantic':-1}
    return out


def intervals(design, books, sem, table):
    groups,_,pseudo_seeds,_,_ = design
    draws = {'semantic': co.draws(sem,None,design)}
    for k,q in books.items():
        draws[k] = co.draws(q,None,design)
        draws['mix_'+k] = co.draws(q,sem,design)
        print('paired',k,flush=True)
    out = {}
    for idx, suffix in enumerate(['','1']):
        estimates = {}
        for key, equation in {**{k:{k:1} for k in draws}, **comparisons()}.items():
            clean,crf = sum(draws[k][idx]*w for k,w in equation.items())
            row = estimates[key] = {}
            for v,sample in [('clean',clean), ('crf32',crf), ('crf32_minus_clean',crf-clean)]:
                # Existing summarizer has a seed axis. Deterministic fits have exactly one score.
                block = np.broadcast_to(sample, (*sample.shape[:2],len(ev.SEEDS),sample.shape[-1]))
                row[v] = ev.summarize(block,pseudo_seeds,groups)
            for m in ['recall', 'fpr']:
                for view in CFG['views']:
                    direct = sum(table[k][view][m+suffix]*w for k,w in equation.items())
                    check(abs(direct-row[view][m]['point']) < 1e-12, 'point check '+key)
        out['estimates'+(suffix or '5')] = pair.trim(estimates,[])
    return out


def decision(table, ci):
    cand,base = table['DR'],table['DI']
    margin = CFG['criteria']
    gains = ci['DR-DI']['crf32']['recall']
    primary = dict(
        crf32=gains['point']>=margin['crf_recall_min_delta'],
        clean=cand['clean']['recall']-base['clean']['recall']>=margin['clean_recall_min_delta'],
        frozen=gains['frozen'][0]>0,
        recalibrated=gains['recalibrated'][0]>0,
        equal=cand['crf32']['eq']>base['crf32']['eq'],
        positive=sum(x>0 for x in gains['source'].values())>=margin['min_positive_sources'],
        leave=min(gains['without_source'].values())>0,
        low=cand['clean']['low']-base['clean']['low']<=margin['max_clean_low_delta'],
        fpr=all(cand[v]['fpr']<=margin['max_fpr'] and
                cand[v]['fpr']-base[v]['fpr']<=margin['max_fpr_delta']+1e-12 for v in CFG['views']))
    extra = dict(aligned=ci['DR-DS']['crf32']['recall']['recalibrated'][0]>0,
                 interaction=ci['lift_DF']['crf32']['recall']['recalibrated'][0]>0,
                 retention=ci['lift_DF']['crf32_minus_clean']['recall']['recalibrated'][0]>0)
    return dict(primary=primary, extra=extra, replace=all(primary.values()),
                discrete_protection=all(primary.values()) and all(extra.values()))


def run():
    start = time.monotonic()
    torch.set_num_threads(3)
    ver = design_check()
    pin(OUT/'identity.json', ver)
    tests = p1_check.run()
    print('oracle',tests,flush=True)
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    views = dict(zip(CFG['views'],[ids,cids],strict=True))
    packs = {view:torch.load(DATA/(view+'.pt'),weights_only=True,map_location='cpu',mmap=True)
             for view in views}
    refs,seals = paired.load_refs(rows,packs['clean'],sets,tuple(views))
    sem = {v:refs[v]['semantic'] for v in views}
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {v:t[1:] for v,t in panels.items()}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    w,weight_check = bal.weights(target,bins,CFG['weight'])
    anchors = pair.load_scores(bal.CFG['run'],[e+'_trace_rare' for e in CFG['encoders']],rows,sets)
    books,models,usage,errors = {},{},{},{}
    table = dict(semantic=pair.describe(sem,sets,info))
    predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    print('cohort verified', len(ids),len(cids),time.monotonic()-start,flush=True)
    for enc, params in CFG['encoders'].items():
        for route, offset in CFG['routes'].items():
            free(OUT,128<<20)
            key = enc+route
            x = {}
            usage[key] = {}
            for v,order in views.items():
                x[v],usage[key][v] = transform(packs[v],order,params,offset,panels[v][0])
                for metric in ('units','nonzero'):
                    check(abs(usage[key][v][metric]-usage[enc+'I'][v][metric])<1e-5, 'conservation')
            model, fit = bal.solve(x['clean'][train],target,w)
            models[key] = [z.tolist() for z in model]
            book = books[key] = {}
            for v,order in views.items():
                scores = predictions[key+'_'+v] = b.score(x[v],model)
                book[v] = dict(zip(order,scores,strict=True))
                if route == 'I':
                    anchor = paired.take(anchors[enc+'_trace_rare'][v],order)
                    errors[key+'_'+v] = float(np.abs(scores-anchor).max())
                    check(errors[key+'_'+v]<1e-8,'independent reference')
            row = table[key] = dict(**pair.describe(book,sets,info),fit=fit)
            mix = bal.fusion.combined(sem,book,sets['calibration'])
            table['mix_'+key] = pair.describe(mix,sets,info)
            print(key,[[round(row[v][m],5) for m in ('recall','eq','fpr','low','recall1','fpr1')]
                       for v in views], 'moved',usage[key]['crf32']['moved_share'],
                  'elapsed',round(time.monotonic()-start,1),flush=True)
            del x
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,val in dict(summary=table,models=models,usage=usage).items():
        p = OUT/(key+'.json')
        pin(p,val)
        files[key] = sha(p)
    ci = intervals(ev.resampling(rows,sets,CFG['rng']),books,sem,table)
    screen = decision(table,ci['estimates5'])
    for key,val in ci.items():
        p = OUT/(key+'.json')
        pin(p,val)
        files[key] = sha(p)
    check(design_check()==ver and len(books)==9 and len(errors)==6,'endpoints')
    pin(OUT/'receipt.json',dict(**ver,verified=True,files=files,oracle=tests,anchors=errors,
         tests=screen,weights=weight_check,seals=seals,semantic=paired.REF_HASH,
         counts=dict(train=int(train.sum()),calibration=len(sets['calibration']),
                     clean=len(sets['clean']),crf32=len(sets['crf32'])),
         torch=str(torch.__version__),numpy=np.__version__,elapsed_s=time.monotonic()-start,
         free_bytes=free(OUT)))
    print('verified',screen,sha(OUT/'receipt.json'),flush=True)


if __name__=='__main__':
    free(main.ROOT,256<<20)
    OUT.mkdir(exist_ok=True,parents=True)
    with lock_new(OUT/'fit.lock'):
        check(not (OUT/'receipt.json').exists(), 'already complete')
        run()
