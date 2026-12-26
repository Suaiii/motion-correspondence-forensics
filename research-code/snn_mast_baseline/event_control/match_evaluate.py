"""Frozen calibration, matched errors and seed/ancestor uncertainty for the write study."""
from pathlib import Path
import sys
import numpy as np
import torch
import match_run as main
import match_bank as b
import paired
from common import CFG, TRAIN, ROOT, free, check, sha, read, pin, lock_new
from contract import read_endpoint
from material import name, load_material
from rates import cutoffs, REAL, HELD, SOURCES
from score import multiplicities, summarize

VIEWS = ('clean','crf32','scale320','scale480')
SPEC, OUT = main.SPEC, main.OUT
SEEDS = SPEC['seeds']
METRICS = ['recall','eq','auc','within','fpr','low','other','seen','mixed','no_sora','recall1','fpr1']


def load_stage():
    rows,data = load_material()
    sets = paired.subsets(rows)
    refs,seals = paired.load_refs(rows,data,sets,VIEWS)
    check(read(ROOT/'control/full/receipt.json')['views']==seals,'cache release')
    bins = read(ROOT/'control/motionfull/receipt.json')['edges']
    info = {k:(np.asarray([name(rows[i]) for i in ids]),
               np.searchsorted(bins,[rows[i]['mean_motion'] for i in ids])) for k,ids in sets.items()}
    check(sets['clean_crf32']==sets['crf32'] and len(sets['calibration'])==1000 and
          bins[0]==SPEC['motion_lte'],'analysis material')
    return rows,sets,seals,info


def endpoint(seed,arm,sets,seals,folder=None):
    new = folder is not None
    if not new:
        folder = TRAIN
    path = folder/f'seed{seed}'/arm
    receipt = read(path/'trained.json')
    ident = read(path/'identity.json')
    prior = read(TRAIN/f'seed{seed}/SD/identity.json')
    check(receipt['identity']==ident and receipt['verified'] and receipt['steps']==CFG['steps'] and
          receipt['visits']==CFG['visits'] and receipt['tails']==CFG['epochs'] and
          receipt['sha256']==sha(path/receipt['file']) and
          all(ident[k]==prior[k] for k in ('epoch_order','clean_sha256','seed')),'training consistency')
    if new:
        sealed = read(path/'receipt.json')
        check(sealed['checkpoint']==receipt['sha256'] and ident['initial']==prior['initial'] and
              sealed['state']==receipt['state_sha256'] and sealed['verified'] and
              all(sealed[k]==ident[k] for k in ('config_sha256','commit','plan','seed','arm')), 'new seals')
    output,hashes = {},{}
    cache_meta = {v:dict(sha256=seals[v]) for v in VIEWS}
    for v in VIEWS:
        ids = sets['calibration']+sets['clean'] if v=='clean' else sets[v]
        scores,record = read_endpoint(path,seed,arm,v,ids,cache_meta,receipt['sha256'])
        check(record['commit']==ident['commit'],'scoring version')
        if new:
            check(sealed['predictions'][v]==record['sha256'],'endpoint release')
        output[v] = dict(zip(ids,scores))
        hashes[v] = record['sha256']
    return output,dict(scores=hashes,commit=ident['commit'],checkpoint=receipt['sha256'],
        state=receipt['state_sha256'],steps=receipt['steps'],speed=receipt['examples_per_sec'],
        elapsed_train_s=receipt['train_seconds'],peak_bytes=receipt['peak_allocated'])


def describe(scores,sets,info):
    cuts = cutoffs(paired.take(scores['clean'],sets['calibration']))
    out = {}
    for key in (*VIEWS,'clean_crf32','clean_scale'):
        v = 'clean' if key.startswith('clean') else key
        out[key] = b.report(paired.take(scores[v],sets[key]),*info[key],cuts)
    return out


def means(report):
    out = {}
    for v in report[0]:
        head = out[v] = {k:float(np.mean([row[v][k] for row in report])) for k in METRICS}
        head['source'] = {k:float(np.mean([row[v]['source'][k]['rate'] for row in report])) for k in SOURCES}
    return out


def decisions(maps,sets,labels):
    cut = cutoffs(paired.take(maps['clean'],sets['calibration']))[0]
    return [paired.take(maps[v],sets['crf32'])>cut for v in ('clean','crf32')]


def paired_errors(cand,ref,labels):
    truth = labels!=REAL
    a,c = [x==truth for x in cand]
    b0,d = [x==truth for x in ref]
    out = {}
    for k in SOURCES:
        g = labels==k
        out[k] = dict(n=int(g.sum()),both_clean_correct=int((g&a&b0).sum()),
                      common_wins=int((g&a&b0&c&~d).sum()),common_losses=int((g&a&b0&~c&d).sum()),
                      repaired=int((g&c&~d).sum()),broken=int((g&d&~c).sum()),
                      added_error=int((g&a&~c).sum()),corrected=int((g&~a&c).sum()))
    return out


def resampling(rows, sets, rng_seed=SPEC['rng']):
    n = SPEC['resamples']
    rng = np.random.default_rng(rng_seed)
    groups, counts = {}, {}
    for key in (REAL, *HELD):
        ids = sorted([s for s in sets['crf32'] if name(rows[s])==key],key=lambda s:rows[s]['ancestor_id'])
        check(len(ids)==len({rows[s]['ancestor_id'] for s in ids})>0,'ancestor collision')
        groups[key] = ids
        counts[key] = multiplicities(rng,n,len(ids))
    seed_counts = multiplicities(rng,n,len(SEEDS))
    calibration = sets['calibration']
    cw = multiplicities(rng,n,len(calibration))
    return groups,counts,seed_counts,calibration,cw


def draws(models, design):
    groups, counts, seeds, cal, cw = design
    n = len(cw)
    z = np.empty((2,n+1,2,len(SEEDS),len(groups)))
    for i,seed in enumerate(SEEDS):
        model = models[seed]
        a = paired.take(model['clean'],cal)
        idx = np.argsort(-a)
        cutoff = a[idx[50]]
        thresholds = a[idx[(cw[:,idx].cumsum(1,dtype=np.uint16)>=51).argmax(1)]]
        for j,v in enumerate(('clean','crf32')):
            for k,(g,ids) in enumerate(groups.items()):
                values = paired.take(model[v],ids)
                hits = values>cutoff
                z[j,0,:,i,k] = hits.mean()
                z[j,1:,0,i,k] = counts[g][:,hits].sum(1)/len(ids)
                z[j,1:,1,i,k] = np.einsum('ij,ij->i',counts[g],values>thresholds[:,None],dtype=np.int64)/len(ids)
    return z


def intervals(books,design,comparisons):
    groups, _,seeds,_,_ = design
    values = {}
    for key,trial in books.items():
        values[key] = draws(trial,design)
        print('bootstrapped',key,flush=True)
    results = {}
    for key,formula in {**{k:{k:1} for k in books},**comparisons}.items():
        a,p = sum(value*values[k] for k,value in formula.items())
        results[key] = {k:summarize(z,seeds,groups) for k,z in
                        [('clean',a),('crf32',p),('crf32_minus_clean',p-a)]}
    return results


def comparisons():
    comp = {}
    for code in ('N','Q'):
        d,f = code+'D',code+'F'
        for a,b0 in [(d,'SD'),(d,'OD'),(d,'AN'),(d,f),(f,'SF')]:
            comp[a+'-'+b0] = {a:1,b0:-1}
        comp[code+'_interaction'] = {d:1,'SD':-1,f:-1,'SF':1}
    comp.update({'QD-ND':{'QD':1,'ND':-1},'QF-NF':{'QF':1,'NF':-1},
                 'reset_interaction':{'QD':1,'ND':-1,'QF':-1,'NF':1}})
    return comp


def screen(table,results,key,ref='SD'):
    a,p = (table[key][k] for k in ('clean','crf32'))
    s,t = (table[ref][k] for k in ('clean','crf32'))
    ch = results[key+'-'+ref]['crf32']['recall']
    rule = SPEC['selection']
    return dict(clean=a['recall']-s['recall']>=rule['min_delta_clean'],
                crf32=p['recall']-t['recall']>=rule['min_delta_crf'],
                equal=p['eq']>t['eq'],low=a['low']-s['low']<=rule['max_clean_low_delta'],
                fpr=max(a['fpr'],p['fpr'])<=rule['max_fpr'],
                clean_delta=a['fpr']-s['fpr']<=rule['max_clean_fpr_delta']+1e-12,
                majority=sum(x>0 for x in ch['source'].values())>=rule['min_positive_sources'],
                seeds=sum(x>0 for x in ch['seed'])>=rule['min_positive_seeds'],
                leave_one=min(ch['without_source'].values())>0)


def evaluate_queue():
    torch.set_num_threads(2)
    code = main.version()
    rows,sets,seals,info = load_stage()
    books,resources,cells,table,errors = {},{},{},{},{}
    config = main.TRAINING
    old = read(ROOT/'control/full/means.json')
    check(sha(ROOT/'control/full/means.json')==read(ROOT/'control/full/receipt.json')['files']['means'],
          'old estimates')
    for arm in [*config['control'],*config['cells']]:
        trained = arm in config['cells']
        books[arm] = {}
        for seed in SEEDS:
            tag = f'{seed}-{arm}'
            model,resources[tag] = endpoint(seed,arm,sets,seals,OUT/'train' if trained else None)
            books[arm][seed] = model
            cells[tag] = describe(model,sets,info)
            if trained:
                labels = info['crf32'][0]
                target = decisions(model,sets,labels)
                base = decisions(books['SD'][seed],sets,labels)
                errors[tag] = paired_errors(target,base,labels)
        avg = table[arm] = means([cells[f'{s}-{arm}'] for s in SEEDS])
        if not trained:
            for k in avg:
                check(all(abs(avg[k][m]-old[k][arm]['raw'][m])<1e-12 for m in paired.NUMERIC if m in avg[k]),
                      'parent mismatch '+arm+' '+k)
        print(arm, [[round(avg[k][m],4) for m in METRICS[:6]] for k in ('clean','crf32')],flush=True)
    results = intervals(books,resampling(rows,sets),comparisons())
    for key in books:
        for view in ('clean','crf32'):
            check(all(abs(table[key][view][m]-results[key][view][m]['point'])<1e-12
                      for m in ('fpr','recall')),'paired reconstruction')
    gates = {key:screen(table,results,key) for key in ('ND','QD')}
    dest = OUT/'deep'
    dest.mkdir(exist_ok=True)
    files = {}
    for filename,obj in dict(averages=table,errors=errors,training=resources,estimates=results,
                             **{'seed'+str(s):{k:t for k,t in cells.items() if k.startswith(str(s))}
                                for s in SEEDS}).items():
        p = dest/(filename+'.json')
        pin(p,obj)
        files[filename] = sha(p)
    pin(dest/'receipt.json',dict(**code,verified=True,files=files,seals=seals,tests=gates,
        queue=read(OUT/'queue.json'),resamples=SPEC['resamples'],rng=SPEC['rng']))


if __name__=='__main__':
    with lock_new(OUT/'evaluate.lock'):
        evaluate_queue()
