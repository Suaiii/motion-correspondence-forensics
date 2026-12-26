"""Equal-weight score fusion with jointly resampled standardizers and threshold."""
import numpy as np
import torch
import match_pair as pair
from match_pair import ev, paired, main, b, name, SEEDS, REAL, HELD, SOURCES, free, check, sha, pin, read, lock_new
from rates import cutoffs
from score import boundaries,weighted_hits,summarize
import swap

CFG = read(main.DOC/'fusion.json')
DEST = main.OUT/CFG['run']


def load(rows,sets,seals):
    relay = main.OUT/'relay1'
    rec = read(relay/'training.json')
    check(rec['verified'] and sha(relay/'training.json')==CFG['training']==read(relay/'receipt.json')['training']
          and sha(main.OUT/'pair1/receipt.json')==CFG['parent'],'preconditions')
    books = {k:pair.combine(t) for k,t in pair.load_scores('bank4',CFG['fixed'],rows,sets).items()}
    books['SD'] = {}
    books.update({k:{} for k in CFG['relay']})
    for s in SEEDS:
        books['SD'][s] = ev.endpoint(s,'SD',sets,seals)[0]
        f = relay/f'seed{s}'/'scores.npz'
        check(sha(f)==rec['training'][str(s)]['predictions'],'sealed relay predictions')
        with np.load(f,allow_pickle=False) as z:
            for k in CFG['relay']:
                books[k][s] = {}
                for v,idx in zip(CFG['views'],['ids','cids']):
                    ids = z[idx].tolist()
                    check(len(ids)==len(set(ids)) and set(ids)==set(rows if v=='clean' else sets[v]),'relay population')
                    books[k][s][v] = dict(zip(ids,z[k+'_'+v],strict=True))
    return books


def combined(sem,temp,cal):
    def stats(x):
        y = paired.take(x['clean'],cal)
        return y.mean(),max(y.std(),CFG['std_floor'])
    mu,sd = stats(sem)
    center,scale = stats(temp)
    book = {}
    for v in CFG['views']:
        ids = sorted(temp[v])
        raw = .5*((paired.take(sem[v],ids)-mu)/sd+(paired.take(temp[v],ids)-center)/scale)
        book[v] = dict(zip(ids,raw,strict=True))
    return book


def bootstrap(sem,temp,design):
    groups,counts,seeds,cal,weights = design
    w = np.vstack((np.ones((1,len(cal)),np.uint8),weights))
    x = np.empty((2,len(w),2,3,len(groups)))
    a = paired.take(sem['clean'],cal)
    for i,seed in enumerate(SEEDS):
        if i and temp[seed] is temp[SEEDS[0]]:
            x[:,:,:,i] = x[:,:,:,0]
            continue
        b0 = temp[seed]
        ratio,cuts = boundaries(a,paired.take(b0['clean'],cal),w,True)
        for j,v in enumerate(CFG['views']):
            for k,(g,ids) in enumerate(groups.items()):
                x[j,:,:,i,k] = weighted_hits(paired.take(sem[v],ids),paired.take(b0[v],ids),counts[g],ratio,cuts)
    return x


def run():
    info = main.version()
    torch.set_num_threads(2)
    rows,data = ev.load_material()
    sets = paired.subsets(rows)
    refs,seals = paired.load_refs(rows,data,sets,ev.VIEWS)
    sem = {v:refs[v]['semantic'] for v in CFG['views']}
    check(CFG['semantic_weight']==.5 and CFG['rank']==51 and CFG['resamples']==main.SPEC['resamples'],'frozen rule')
    books = load(rows,sets,seals)
    edges = read(main.ROOT/'control/motionfull/receipt.json')['edges']
    meta = {v:(np.asarray([name(rows[i]) for i in sets[v]]),np.searchsorted(edges,[rows[i]['mean_motion']
                 for i in sets[v]])) for v in CFG['views']}
    labels = meta['crf32'][0]
    design = ev.resampling(rows,sets,CFG['rng'])
    cases = {'semantic':pair.describe(sem,sets,meta)}
    averages = {'semantic':ev.means([cases['semantic']])}
    sem_dec = ev.decisions(sem,sets,labels)
    errors = {}
    estimates = {'semantic':ev.draws(pair.combine(sem),design)}
    for key,models in books.items():
        rows_out = []
        for seed,model in models.items():
            tag = key if key in CFG['fixed'] else f'{seed}_{key}'
            combined_map = combined(sem,model,sets['calibration'])
            cases[tag] = pair.describe(combined_map,sets,meta)
            rows_out.append(cases[tag])
            errors[tag] = {v:pair.overlap(y,baseline,labels) for v,y,baseline in
                  zip(CFG['views'],ev.decisions(combined_map,sets,labels),sem_dec)}
            if key in CFG['fixed']:
                break
        averages[key] = ev.means(rows_out)
        estimates[key] = bootstrap(sem,models,design)
        print(key,[[round(averages[key][v][k],4) for k in ('recall','eq','auc','fpr','low')] for v in CFG['views']],flush=True)
    results = {}
    def add(key,x):
        results[key] = {v:summarize(z,design[2],design[0]) for v,z in zip(
             ['clean','crf32','crf32_minus_clean'],(x[0],x[1],x[1]-x[0]))}
    for key,x in estimates.items():
        add(key,x)
        if key!='semantic':
            add(key+'-semantic',x-estimates['semantic'])
        if key not in ('semantic',CFG['primary']):
            add(CFG['primary']+'-'+key,estimates[CFG['primary']]-x)
        for v in CFG['views']:
            check(all(abs(results[key][v][k]['point']-averages[key][v][k])<1e-12 for k in ('recall','fpr')),
                  'direct and resampled points')
    pair.trim(results,['SD',*CFG['relay']])
    base,top = averages['semantic'],averages[CFG['primary']]
    def gap(v,m):
        return top[v][m]-base[v][m]
    tests = dict(clean=gap('clean','recall')>=-.01,crf=gap('crf32','recall')>=.02,equal=gap('crf32','eq')>0,
        level=max(z['fpr'] for z in top.values())<=.055,low=gap('clean','low')<=0,
        excess=max(gap(v,'fpr') for v in CFG['views'])<=.005+1e-12,
        resampled=results[CFG['primary']+'-semantic']['crf32']['recall']['recalibrated'][0]>0)
    files = {}
    for k,obj in dict(averages=averages,estimates=results,results=cases,overlap=errors).items():
        p = DEST/(k+'.json')
        pin(p,obj)
        files[k] = sha(p)
    check(main.version()==info,'revision')
    pin(DEST/'receipt.json',dict(**info,verified=True,task=CFG['run'],tests=tests,files=files,
         protocol=sha(main.DOC/'FUSION.md'),settings=sha(main.DOC/'fusion.json'),parent_analysis=CFG['parent'],
         relay=CFG['training'],seals=seals,semantic=paired.REF_HASH,rng=CFG['rng'],resamples=CFG['resamples']))
    print('verified',tests,sha(DEST/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,128<<20)
    DEST.mkdir(exist_ok=True)
    with lock_new(DEST/'analysis.lock'):
        run()
