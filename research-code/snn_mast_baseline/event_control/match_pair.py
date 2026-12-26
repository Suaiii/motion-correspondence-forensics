"""Paired diagnostic estimates for fixed spike readouts and the frozen trained models."""
import numpy as np
import torch
import match_evaluate as ev
import paired
from match_evaluate import SEEDS, b, main, read, sha, check, pin, lock_new, free, cutoffs, HELD, REAL, SOURCES
from material import name

CFG = read(main.DOC/'pair.json')
DEST = main.OUT/CFG['run']


def load_scores(folder,tags,rows,sets):
    p = main.OUT/folder
    meta = read(p/'receipt.json')
    stamp = meta.get('files',meta)
    check(meta['verified'] and sha(p/'scores.npz')==stamp['scores'] and
          sha(p/'summary.json')==stamp['summary'],'sealed inputs '+folder)
    result = {k:{} for k in tags}
    with np.load(p/'scores.npz',allow_pickle=False) as z:
        for v,key in [('clean','ids'),('crf32','cids')]:
            ordered = z[key].tolist()
            check(len(set(ordered))==len(ordered) and set(ordered)==set(rows if v=='clean' else sets[v]),
                  'score population')
            for k in tags:
                x = z[k+'_'+v]
                check(x.shape==(len(ordered),) and np.isfinite(x).all(),'score alignment')
                result[k][v] = dict(zip(ordered,x,strict=True))
    return result


def combine(q):
    # Singleton deterministic models have one fitted score per video. Broadcast that fixed
    # score only within contrasts to keep the matched seed index of the other endpoint.
    return q if list(q)==SEEDS else dict.fromkeys(SEEDS,q)


def trim(table,random):
    for key,views in table.items():
        if not any(k in random for k in key.split('-')):
            for row in views.values():
                for result in row.values():
                    for field in ('seed','without_seed'):
                        del result[field]
    return table


def describe(book,sets,info):
    result = {}
    for v in CFG['views']:
        cal = paired.take(book['clean'],sets['calibration'])
        result[v] = b.report(paired.take(book[v],sets[v]),*info[v],cutoffs(cal))
    return result


def overlap(a,b0,groups):
    return {k:dict(n=int((groups==k).sum()),both=int((a&b0&(groups==k)).sum()),
        candidate_only=int((a&~b0&(groups==k)).sum()),other_only=int((b0&~a&(groups==k)).sum()),
        neither=int((~a&~b0&(groups==k)).sum())) for k in SOURCES}


def stage():
    v = main.version()
    torch.set_num_threads(3)
    rows,sets,seals,info = ev.load_stage()
    root = main.OUT/'bank4'
    audit = read(root/'check.json')
    check(sha(root/'check.json')==CFG['audit'] and audit['verified'] and
          sha(root/'receipt.json')==audit['bank_receipt'] and CFG['resamples']==ev.SPEC['resamples'],
          'verified inputs')
    books,cell,means,errors,extra,saved = {},{},{},{},{},{}
    for group,keys in CFG['upstream'].items():
        books.update(load_scores(group,keys,rows,sets))
        saved.update({k:read(main.OUT/group/'summary.json')[k] for k in keys})
    for arm in ('SD','SF'):
        books[arm] = {seed:ev.endpoint(seed,arm,sets,seals)[0] for seed in SEEDS}
        tags = [f'{s}_{arm}_both' for s in SEEDS]
        store = load_scores('tap1',tags,rows,sets)
        books['tap'+arm] = {s:store[k] for s,k in zip(SEEDS,tags)}
        saved.update({'tap'+arm+str(s):read(main.OUT/'tap1/summary.json')[k] for s,k in zip(SEEDS,tags)})
    with np.load(paired.REF,allow_pickle=False) as z:
        for arm in CFG['references']:
            books[arm] = {'clean':dict(zip(z['sample_id'].tolist(),z[arm+'_logit'],strict=True))}
    pack = torch.load(b.DATA/'crf32.pt',weights_only=True,map_location='cpu',mmap=True)
    for arm,z in paired.reference_scores(pack,read(paired.REF.with_suffix('.json'))['model']).items():
        books[arm]['crf32'] = dict(zip((r['sample_id'] for r in pack['rows']),z,strict=True))
    labels = info['crf32'][0]
    top = CFG['candidate']
    candidate = ev.decisions(books[top],sets,labels)
    for key,trial in books.items():
        estimates = []
        for s,m in (trial.items() if key in CFG['stochastic'] else [('',trial)]):
            tag = key+str(s)
            q = cell[tag] = describe(m,sets,info)
            if tag in saved:
                check(q=={k:saved[tag][k] for k in CFG['views']},'reference '+tag)
            estimates.append(q)
            hits = ev.decisions(m,sets,labels)
            errors[tag] = ev.paired_errors(candidate,hits,labels)
            extra[tag] = {k:overlap(a,p,labels) for k,a,p in zip(CFG['views'],candidate,hits)}
        means[key] = ev.means(estimates)
        print(key,[[round(means[key][k][m],5) for m in ev.METRICS[:6]] for k in CFG['views']],flush=True)
    contrasts = [(top,k) for k in books if k!=top]+CFG['other_pairs']
    compare = {a+'-'+c:{a:1,c:-1} for a,c in contrasts}
    design = ev.resampling(rows,sets,CFG['rng'])
    intervals = trim(ev.intervals({k:combine(q) for k,q in books.items()},design,compare),CFG['stochastic'])
    for key,q in means.items():
        check(all(abs(q[k][m]-intervals[key][k][m]['point'])<1e-12
                  for k in CFG['views'] for m in ('fpr','recall')),'bootstrapped point')
    gates = {}
    for ref in ('SD','shared_D_joint','base_D_both','F_count','Z_count'):
        change = intervals[top+'-'+ref]['crf32']['recall']
        diff = {k:{m:means[top][k][m]-means[ref][k][m] for m in ev.METRICS} for k in CFG['views']}
        gates[ref] = dict(delta=diff,positive=sum(x>0 for x in change['source'].values()),
            min_leave_source=min(change['without_source'].values()),
            fpr_strict=all(d['fpr']<=CFG['fpr_tolerance']+1e-12 for d in diff.values()))
    files = {}
    for key,payload in dict(estimates=intervals,averages=means,results=cell,errors=errors,overlap=extra).items():
        path = DEST/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(v==main.version(),'revision')
    pin(DEST/'receipt.json',dict(**v,verified=True,files=files,seals=seals,tests=gates,
        sources={k:sha(main.OUT/k/'receipt.json') for k in [*CFG['upstream'],'tap1']},
        audit=CFG['audit'],protocol=sha(main.DOC/'PAIRED.md'),settings=sha(main.DOC/'pair.json'),
        stochastic=CFG['stochastic'],resamples=CFG['resamples'],rng=CFG['rng']))
    print('verified',sha(DEST/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,128<<20)
    DEST.mkdir(exist_ok=True)
    with lock_new(DEST/'analyze.lock'):
        stage()
