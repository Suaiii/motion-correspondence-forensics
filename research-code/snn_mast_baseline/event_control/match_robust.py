"""Post-selection diagnostics for training cost and pulse trace, without refitting."""
import numpy as np
import torch
import match_balance as bal
import match_stress as st
from match_balance import fusion,ev,b,main,read,pin,free,sha,check,lock_new,pair,paired,HELD,REAL,swap,name

CFG = read(main.DOC/'robust.json')
OUT = main.OUT/CFG['run']


def ci(x):
    return dict(point=float(x[0]),frozen=np.percentile(x[1:],[2.5,97.5]).tolist())


def stratify(values,cuts,labels,bins,comp):
    rng = np.random.default_rng(CFG['rng'])
    n = CFG['resamples']
    groups = {g:labels==g for g in (REAL,*HELD)}
    groups.update(low=(labels==REAL)&(bins==0),other=(labels==REAL)&(bins!=0))
    draws = {k:ev.multiplicities(rng,n,int(m.sum())) for k,m in groups.items()}
    def distribution(z):
        q = {}
        for k,mask in groups.items():
            hits = z[mask]
            q[k] = np.r_[hits.mean(),draws[k][:,hits].sum(1)/len(hits)]
        return np.stack([q[REAL],q['low'],q['other'],np.mean([q[g] for g in HELD],0)])
    data,overlap = {},{}
    for view,models in values.items():
        correct = {k:x>cuts[k][0] for k,x in models.items()}
        y = {k:distribution(v) for k,v in correct.items()}
        overlap[view] = {}
        for a,d in comp:
            y[a+'-'+d] = y[a]-y[d]
            overlap[view][a+'-'+d] = pair.overlap(correct[a],correct[d],labels)
        data[view] = y
    def summarize(d):
        return dict(zip(['fpr','low','other','recall'],map(ci,d)))
    out = {v:{k:dict(level=summarize(x),minus_clean=summarize(x-data['clean'][k])) for k,x in y.items()}
           for v,y in data.items()}
    return out,overlap


def full(rows,sets,sem,books,edges):
    p,ref = CFG['primary'],CFG['base']
    c = 'D_count_rare'
    fused = {k:fusion.combined(sem,q,sets['calibration']) for k,q in books.items()}
    designs = ev.resampling(rows,sets,CFG['rng'])
    contrasts = [(p,k) for k in CFG['arms'] if k!=p]+[(c,ref),(c,'F_count_rare'),(c,'Z_count_rare')]
    intervals = bal.intervals(books,designs,ref,contrasts)
    paired_fused = bal.intervals(dict(**books,semantic=sem),designs,'semantic',
                                 [(k,'semantic') for k in books]+contrasts,sem)
    ids = sets['crf32']
    data = {**books,**{'mix_'+k:a for k,a in fused.items()},'semantic':sem}
    values = {v:{k:paired.take(q[v],ids) for k,q in data.items()} for v in CFG['views']}
    cuts = {k:b.cutoffs(paired.take(q['clean'],sets['calibration'])) for k,q in data.items()}
    bins = np.searchsorted(edges,[rows[i]['mean_motion'] for i in ids])
    labels = np.asarray([name(rows[i]) for i in ids])
    comparisons = contrasts+[('mix_'+k,'semantic') for k in books]+[('mix_'+x,'mix_'+y) for x,y in contrasts]
    frozen,errors = stratify(values,cuts,labels,bins,comparisons)
    one,_ = stratify(values,{k:c[1:] for k,c in cuts.items()},labels,bins,comparisons)
    for key,q in frozen['clean'].items():
        if '-' in key:
            continue
        mix = key.startswith('mix_') or key=='semantic'
        name0 = key.removeprefix('mix_')
        table = read(bal.OUT/('fused.json' if mix else 'summary.json'))[name0]
        output = paired_fused if mix else intervals
        for view in CFG['views']:
            for metric in ['recall','fpr']:
                check(abs(output[name0][view][metric]['point']-table[view][metric])<1e-12 and
                      abs(frozen[view][key]['level'][metric]['point']-table[view][metric])<1e-12 and
                      abs(one[view][key]['level'][metric]['point']-table[view][metric+'1'])<1e-12,'score anchor')
    return cuts,comparisons,dict(temporal=intervals,fusion=paired_fused,full5=frozen,full1=one,errors=errors)


def stress(rows,sets,sem,books,edges,cuts,comparisons):
    ids = [r['sample_id'] for r in st.source.panel()]
    check(sorted(set(sets['crf32']) & set(sets['scale320']) & set(sets['scale480']))==ids and
          len(ids)==len({rows[i]['ancestor_id'] for i in ids})==st.CFG['n'],'sample')
    labels = np.asarray([name(rows[i]) for i in ids])
    bins = np.searchsorted(edges,[rows[i]['mean_motion'] for i in ids])
    params = read(bal.OUT/'models.json')
    features = read(st.DEST/'features.json')
    old = read(st.DEST/'receipt.json')
    check(sha(st.DEST/'features.json')==old['features'] and
          sha(st.DEST/'scores.npz')==old['files']['scores'],'sealed panel')
    results,values = {},{}
    def stats(q):
        a = paired.take(q['clean'],sets['calibration'])
        return a.mean(),max(a.std(),1e-6)
    center,scale = stats(sem)
    with np.load(st.DEST/'scores.npz',allow_pickle=False) as parent:
        check(parent['sample_id'].tolist()==ids,'ordering')
        for view in CFG['conditions']:
            pack = st.material(rows,ids,view,features)
            pack['rows'] = [rows[i] for i in ids]
            semantic = paired.reference_scores(pack,read(paired.REF.with_suffix('.json'))['model'])['semantic']
            check(np.max(abs(semantic-parent['semantic_'+view]))<1e-8,'semantic reference')
            tab = values[view] = {'semantic':semantic}
            for arm in 'DFZ':
                x = bal.transform(pack,ids,arm)
                for tag in books:
                    if tag[0]!=arm:
                        continue
                    n = 1288 if '_trace_' in tag else 896
                    model = [np.asarray(a) for a in params[tag]]
                    z = tab[tag] = b.score(x[:,:n],model)
                    if view in CFG['views']:
                        check(np.max(abs(z-paired.take(books[tag][view],ids)))<1e-8,'temporal reference')
                    m,s = stats(books[tag])
                    tab['mix_'+tag] = .5*((z-m)/s+(semantic-center)/scale)
            q = results[view] = {k:b.report(x,labels,bins,cuts[k]) for k,x in tab.items()}
            print(view,[[k,*[round(q[k][m],4) for m in ['recall','fpr','eq','low']]]
                        for k in [CFG['primary'],CFG['base'],'mix_'+CFG['primary'],'semantic']],flush=True)
    frozen,_ = stratify(values,cuts,labels,bins,comparisons)
    return dict(panel=results,paired=frozen)


def run():
    ver = main.version()
    torch.set_num_threads(3)
    check(sha(bal.OUT/'receipt.json')==CFG['balance'] and sha(st.DEST/'receipt.json')==CFG['stress']
          and CFG['conditions']==st.CFG['conditions'] and CFG['resamples']==main.SPEC['resamples'],'locked inputs')
    stamp = read(bal.OUT/'receipt.json')
    for key in ('models','fused','summary'):
        check(sha(bal.OUT/(key+'.json'))==stamp['files'][key],'sealed weights and metrics')
    rows,data = ev.load_material()
    sets = paired.subsets(rows)
    refs,seals = paired.load_refs(rows,data,sets,ev.VIEWS)
    sem = {k:refs[k]['semantic'] for k in CFG['views']}
    edges = read(main.ROOT/'control/motionfull/receipt.json')['edges']
    books = pair.load_scores(bal.CFG['run'],CFG['arms'],rows,sets)
    cuts,comparisons,reports = full(rows,sets,sem,books,edges)
    reports.update(stress(rows,sets,sem,books,edges,cuts,comparisons))
    files = {}
    for key,items in reports.items():
        path = OUT/(key+'.json')
        pin(path,items)
        files[key] = sha(path)
    check(main.version()==ver,'revision')
    pin(OUT/'receipt.json',dict(**ver,verified=True,task=CFG['run'],files=files,settings=sha(main.DOC/'robust.json'),
        protocol=sha(main.DOC/'ROBUST.md'),seals=seals,balance=CFG['balance'],stress=CFG['stress'],
        rng=CFG['rng'],resamples=CFG['resamples']))
    print('sealed',sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,128<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'results.lock'):
        run()
