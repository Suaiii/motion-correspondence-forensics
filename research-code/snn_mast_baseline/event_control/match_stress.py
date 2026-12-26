"""Matched six-condition analysis, anchored to frozen count models and calibrated detectors."""
import numpy as np
import torch
import match_pair as pair
import match_bank4 as bank
import match_render as source
from match_render import CFG, DEST
from match_pair import ev, paired, main, b, name, SEEDS, REAL, HELD, SOURCES, free, check, sha, pin, read, lock_new
from rates import cutoffs
import swap


def count_logits(pack,models):
    z = {}
    for arm in 'DZF':
        a = np.vstack([bank.extract(bank.prev.write(x.double(),'base'),arm).numpy()
                       for x in pack['residual'].split(72)])
        for suffix,cols in [('count',np.r_[:896]),('nested',np.r_[:896,1288:1680])]:
            tag = arm+'_'+suffix
            z[tag] = b.score(np.ascontiguousarray(a[:,cols]),[np.asarray(e) for e in models[tag]])
    return z


def material(rows,ids,view,features):
    if view in ('crf24','crf40'):
        archive = DEST/(view+'.npz')
        check(sha(archive)==features['files'][view[3:]],'rendered grid archive')
        with np.load(archive,allow_pickle=False) as z:
            check(ids==z['sample_id'].tolist() and [rows[i]['ancestor_id'] for i in ids]==z['ancestor_id'].tolist(),
                  'rendered cache identity')
            return {k:torch.from_numpy(z[k]) for k in ('residual','video')}
    path = b.DATA/(view+'.pt')
    check(sha(path)==features['panel']['caches'][view],'original release')
    pack = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    pos = {k['sample_id']:i for i,k in enumerate(pack['rows'])}
    return {k:pack[k][[pos[i] for i in ids]] for k in ('residual','video')}


def build(rows,sets,ids,refs,seals,features):
    tags = CFG['matched']+CFG['additional']
    root = main.OUT/'bank4'
    rec = read(root/'receipt.json')
    check(rec['files']['models']==sha(root/'models.json'),'frozen readouts')
    models = read(root/'models.json')
    fixed = pair.load_scores('bank4',tags,rows,sets)
    fixed.update({k:{v:ref[k] for v,ref in refs.items()} for k in CFG['reference']})
    constants = {k:{'clean':paired.take(q['clean'],sets['calibration'])} for k,q in fixed.items()}
    deep = {}
    for arm in CFG['baseline']:
        for s in SEEDS:
            key = f'{s}_{arm}'
            book,meta = ev.endpoint(s,arm,sets,seals)
            check(meta['checkpoint']==features['models'][key]['checkpoint'],'same deep weights')
            constants[key] = {'clean':paired.take(book['clean'],sets['calibration'])}
            deep[key] = book
    check(sha(DEST/'logits.npz')==features['files']['logits'],'deep logits')
    values = {}
    with np.load(DEST/'logits.npz',allow_pickle=False) as z:
        check(ids==z['sample_id'].tolist() and [rows[i]['ancestor_id'] for i in ids]==z['ancestor_id'].tolist(),
              'neural input identities')
        for view in CFG['conditions']:
            pack = material(rows,ids,view,features)
            y = count_logits(pack,models)
            y.update(paired.reference_scores(pack,read(paired.REF.with_suffix('.json'))['model']))
            for k,book in fixed.items():
                if view in book:
                    check(np.max(np.abs(y[k]-paired.take(book[view],ids)))<1e-8,'same fixed score '+k)
            for key,book in deep.items():
                if view=='crf32':
                    swap.compare(z[key+'_'+view],paired.take(book[view],ids),features['models'][key]['threshold'])
                y[key] = paired.take(book[view],ids) if view in book else z[key+'_'+view]
            values[view] = y
    return {k:cutoffs(item['clean']) for k,item in constants.items()},values


def intervals(values,cuts,labels):
    rng = np.random.default_rng(CFG['rng'])
    n = CFG['resamples']
    rngs = {g:ev.multiplicities(rng,n,int((labels==g).sum())) for g in [REAL,*HELD]}
    seeds = ev.multiplicities(rng,n,len(SEEDS))/len(SEEDS)
    weights = np.vstack((np.full((1,len(SEEDS)),1/len(SEEDS)),seeds))
    def score(y,key):
        x = y[key]>cuts[key][0]
        cells = []
        for g,w in rngs.items():
            v = x[labels==g]
            cells.append(np.r_[v.mean(),w[:,v].sum(1)/len(v)])
        return np.stack((cells[0],np.mean(cells[1:],0)),1)
    def stat(x):
        return {k:dict(point=float(x[0,i]),frozen=np.percentile(x[1:,i],[2.5,97.5]).tolist())
                for i,k in enumerate(['fpr','recall'])}
    draws = {}
    for view,y in values.items():
        x = {k:score(y,k) for k in cuts}
        p = {k:x[k] for k in (*CFG['matched'],*CFG['additional'],*CFG['reference'])}
        for arm in CFG['baseline']:
            p[arm] = sum(weights[:,i,None]*x[f'{s}_{arm}'] for i,s in enumerate(SEEDS))
        for ref in ('SD','SF','Z_count','F_count','statistics'):
            p[CFG['main']+'-'+ref] = p[CFG['main']]-p[ref]
        draws[view] = p
    return {v:{k:dict(level=stat(x),minus_clean=stat(x-draws['clean'][k])) for k,x in q.items()}
            for v,q in draws.items()}


def run():
    v = source.identity()
    torch.set_num_threads(3)
    features = read(DEST/'features.json')
    check(features['verified'] and features['renders']==sha(DEST/'renders.json') and
          features['settings']==v['settings'],'sealed inputs')
    ids = [r['sample_id'] for r in source.panel()]
    rows,data = ev.load_material()
    sets = paired.subsets(rows)
    refs,seals = paired.load_refs(rows,data,sets,ev.VIEWS)
    check(sorted(set(sets['crf32'])&set(sets['scale320'])&set(sets['scale480']))==ids and
          len(ids)==len({rows[i]['ancestor_id'] for i in ids})==CFG['n'],'frozen sample')
    cuts,values = build(rows,sets,ids,refs,seals,features)
    labels = np.asarray([name(rows[i]) for i in ids])
    edges = read(main.ROOT/'control/motionfull/receipt.json')['edges']
    bins = np.searchsorted(edges,[rows[i]['mean_motion'] for i in ids])
    check(sum(labels==REAL)==512 and sum(np.isin(labels,HELD))==568 and sum((labels==REAL)&(bins==0))==47,
          'conditional denominators')
    estimates = intervals(values,cuts,labels)
    reports,means,errors = {},{},{}
    scores = dict(sample_id=np.asarray(ids),ancestor_id=np.asarray([rows[i]['ancestor_id'] for i in ids]))
    for view,y in values.items():
        reports[view],means[view],errors[view] = {},{},{}
        for key,z in y.items():
            scores[key+'_'+view] = z
            reports[view][key] = b.report(z,labels,bins,cuts[key])
            before = values['clean'][key]>cuts[key][0]
            after = z>cuts[key][0]
            errors[view][key] = pair.overlap(before,after,labels)
        for tag in (*CFG['matched'],*CFG['additional'],*CFG['reference'],*CFG['baseline']):
            keys = [f'{s}_{tag}' for s in SEEDS] if tag in CFG['baseline'] else [tag]
            r = ev.means([{view:reports[view][k]} for k in keys])[view]
            means[view][tag] = r
            check(all(abs(r[k]-estimates[view][tag]['level'][k]['point'])<1e-12 for k in ['fpr','recall']),
                  'paired reconstruction')
        print(view,[[k,*[round(means[view][k][f],4) for f in ('recall','eq','fpr','low')]]
                   for k in [*CFG['matched'],'SD','SF','semantic']],flush=True)
    files = {'scores':swap.save(DEST/'scores.npz',scores)}
    for k,obj in dict(averages=means,results=reports,transitions=errors,estimates=estimates).items():
        path = DEST/(k+'.json')
        pin(path,obj)
        files[k] = sha(path)
    check(v==source.identity(),'revision')
    pin(DEST/'receipt.json',dict(**v,verified=True,files=files,caches=seals,features=sha(DEST/'features.json'),
        panel=features['panel'],resamples=CFG['resamples'],rng=CFG['rng'],
        transition_keys=['candidate_only=positive only on clean','other_only=positive only on current view']))
    print('verified',sha(DEST/'receipt.json'))


if __name__=='__main__':
    free(DEST,32<<20)
    with lock_new(DEST/'scores.lock'):
        run()
