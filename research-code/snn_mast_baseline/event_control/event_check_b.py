"""Independent CPU audit of the event probes, from cached FP32 maps to paired intervals."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OMP_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')

from collections import Counter, defaultdict
import numpy as np
import torch

from material import CLEAN, COHORT, CONFIG, DATA, DEV, ROOT, load_material, records
from common import REPO, check, free, lock_new, pin, read, sha, snapshot

RECORD = REPO/'research/records/2026-12-26-snn-event-split'
SPEC = read(RECORD/'run.json')
OUT = ROOT.parent/SPEC['run']/'b'
REAL, SEEN, MIX = 'kinetics400', 'pika', 'WildScrape'
HELD = tuple(CONFIG['unseen'])
MASKS = ('100','010','001','110','101','011','111')
PAIRS = ('100-010','111-011','111-101','111-110')
PANELS = ('clean','crf32','crf32_minus_clean')
REF = ROOT/'eval/refs/refs.npz'
PARENTS = {
    'control/full/receipt.json': '8e45297c79f4d511379c99097365a1f58575c14e8ae55b2b83170d397bdab0b2',
    'control/motionfull/receipt.json': 'c20bcaab194ed74fd66cd9f544260d587e4a476a0fc107735994925dc92649fd',
    'control/exposure.json': '69a9381028fa6f75cc5ea4509c949398b06359534b1e015ec85ff388e5d4e56d',
}


class Audit:
    def __init__(self):
        self.checked = Counter()
        self.errors = defaultdict(float)

    def compare(self, tag, actual, reported, tolerance=1e-12):
        a, b = np.asarray(actual), np.asarray(reported)
        check(a.shape==b.shape, (tag,'shape',a.shape,b.shape))
        delta = float(np.abs(a.astype(float)-b.astype(float)).max())
        check(delta<=tolerance, (tag,delta,tolerance))
        self.checked[tag] += a.size
        self.errors[tag] = max(self.errors[tag],delta)


def inputs():
    v = snapshot()
    signed = read(OUT/'receipt.json')
    check(signed['verified'] and signed['config']==sha(RECORD/'run.json') and
          signed['plan']==sha(RECORD/'PLAN.md') and signed['protocol']==sha(RECORD/'b/PROTOCOL.md')
          and signed['run']==SPEC['run'] and signed['upstream']==ROOT.name==SPEC['upstream']
          and signed['settings']==SPEC['b']==dict(masks=list(MASKS),rng=2026122603,resamples=4000),
          'B contract')
    check(set(signed['files'])=={'scores.npz','models.json','summary.json','intervals.json'} and
          all(sha(OUT/k)==h for k,h in signed['files'].items()),'B artifact changed')
    check(signed['parents']==PARENTS and all(sha(ROOT/k)==h for k,h in PARENTS.items()),'parent')
    full = read(ROOT/'control/full/receipt.json')
    check(signed['cohort']==COHORT and signed['clean']==CLEAN==full['views']['clean'] and
          signed['crf32']==full['views']['crf32']==sha(DATA/'crf32.pt') and
          signed['refs']==full['reference_sha256']==sha(REF) and
          sha(ROOT/'control/full/references.json')==full['files']['references'], 'source seals')
    manifest = ROOT.parents[1]/CONFIG['source']
    check(signed['manifest']==CONFIG['source_sha256']==sha(manifest), 'manifest seal')
    return dict(commit=v['commit'], archive=v['archive_sha256'], run=SPEC['run'],
                config=signed['config'],plan=signed['plan'],protocol=signed['protocol'],
                producer=signed['commit'],receipt=sha(OUT/'receipt.json'), files=signed['files']), manifest


def coordinates(rows, crf, scores, manifest):
    """Use clean physical row as common coordinate; explicitly map every CRF and score row to it."""
    ids = list(rows)
    cids = [r['sample_id'] for r in crf]
    index = {v:k for k,v in enumerate(ids)}
    key = lambda r:(r['ancestor_id'],r['expected_sha256'],r['label'],r['generator'] or '',r['real_source'] or '')
    universe = {r['sample_id']:key(r) for r in records(manifest)}
    check(len(universe)==38044 and len(ids)==len(index)==23557 and len(cids)==len(set(cids))==10544,
          'unique sample IDs')
    check(all(len({r[k] for r in rows.values()})==len(ids) for k in ('expected_sha256','ancestor_id')),
          'duplicate media or ancestor')
    for sid,r in rows.items():
        check(universe[sid]==key(r) and r['condition']=='clean' and r['index']==index[sid] and
              ((r['label']==0 and r['real_source']==REAL and not r['generator']) or
               (r['label']==1 and not r['real_source'] and r['generator'] in (*HELD,SEEN,MIX))),
              'manifest role')
    for sid,r in zip(cids,crf):
        check(r['condition']=='crf32' and r['split']==rows[sid]['split']==DEV and key(rows[sid])==key(r)
              and rows[sid]['native_pts']==r['native_pts']==r['render']['rendered_pts'], 'CRF identity')
    for samples,ancestors,keys in [('sample_id','ancestor_id',ids),('crf_id','crf_ancestor_id',cids)]:
        check(scores[samples].tolist()==keys and scores[ancestors].tolist()==
              [rows[i]['ancestor_id'] for i in keys], 'score ID order')
    labels = np.array([r['real_source'] or r['generator'] for r in rows.values()])
    splits = np.array([r['split'] for r in rows.values()])
    train,cal,dev = [np.flatnonzero(splits==s) for s in ('train','calibration',DEV)]
    paired = np.array([index[i] for i in cids])
    check(Counter(labels[train])=={REAL:6000, SEEN:6000} and Counter(labels[cal])=={REAL:1000}
          and len(dev)==10557 and sum(labels[paired]==REAL)==2000 and sum(labels[paired]==SEEN)==1000
          and sum(labels[paired]==MIX)==668 and set(labels[paired])=={REAL,SEEN,MIX,*HELD}
          and set(ids[i] for i in dev)-set(cids)==
          {s for s,r in rows.items() if r['split']==DEV and (r['width']%2 or r['height']%2)}
          and all(rows[s]['generator']==MIX for s in set(ids[i] for i in dev)-set(cids)), 'splits')
    motion = np.array([r['mean_motion'] for r in rows.values()])
    edges = np.percentile(motion[train[labels[train]==REAL]],np.arange(10,100,10))
    check(edges[0]==SPEC['motion_lte'] and np.array_equal(edges,read(ROOT/'control/motionfull/receipt.json')['edges']),
          'training deciles')
    return labels,train,cal,dev,paired,(motion[:,None]>edges).sum(1),scores['ancestor_id']


def features(pack):
    """Independent NumPy two-pass population moments on each 14x14 map."""
    n = len(pack['rows'])
    maps = pack['residual'].numpy()
    check(maps.shape==(n,8,7,14,14) and maps.dtype==np.float32 and not maps[:,0].any(), 'maps')
    result = np.empty((n,8,2,7))
    for k in range(0,n,128):
        s = slice(k,k+128)
        x = maps[s].astype(float)
        avg = x.sum(axis=(3,4))/196
        result[s,:,0] = avg
        result[s,:,1] = np.sqrt(((x-avg[...,None,None])**2).sum(axis=(3,4))/196)
    check(np.isfinite(result).all(),'nonfinite feature')
    return result.reshape(n,112)


def project(x, model):
    w = np.asarray(model['weights_bias'])
    check(w.shape==(x.shape[1]+1,) and np.all(np.asarray(model['scale'])>0), 'model shape')
    return np.einsum('ij,j->i',(x-model['mean'])/model['scale'],w[:-1])+w[-1]


def thresholds(cal):
    ordered = np.sort(cal)[::-1]
    return ordered[[50,10]]


def fit_checks(mask, x, y, train, cal, labels, m, report, scores, audit):
    channels = [0,0,0,1,1,2,2]
    keep = [i for i in range(112) if mask[channels[i%7]]=='1']
    check(keep==m['columns'], 'feature selection '+mask)
    tr = x[train][:,keep]
    mean = tr.mean(0)
    scale = np.maximum(1e-6,np.sqrt(np.mean((tr-mean)**2,axis=0)))
    audit.compare('center',mean,m['mean'],1e-11)
    audit.compare('scale',scale,m['scale'],1e-11)
    w = np.asarray(m['weights_bias'])
    target = (labels[train]==SEEN).astype(float)
    z = (tr-mean)/scale
    logits = z @ w[:-1]+w[-1]
    residual = (1+np.tanh(.5*logits))/2-target
    gradient = np.r_[np.mean(z*residual[:,None],axis=0)+.001*w[:-1],residual.mean()]
    largest = float(np.max(np.abs(gradient)))
    loss = np.mean(np.logaddexp(0.,(1.-2.*target)*logits))+.0005*w[:-1].dot(w[:-1])
    check(largest<=1e-8 and 0<=report['fit']['iterations']<=80, ('fit',mask,largest))
    audit.compare('loss',loss,report['fit']['loss'],1e-9)
    local = [project(a[:,keep],m) for a in (x,y)]
    saved = [scores[k+mask] for k in ('clean_','crf_')]
    cuts = thresholds(saved[0][cal])
    audit.compare('threshold',cuts[0],report['threshold'])
    recalculated = thresholds(local[0][cal])
    audit.compare('reconstructed_cut',recalculated,cuts,1e-8)
    for j,(a,b) in enumerate(zip(local,saved)):
        audit.compare('logit',a,b,1e-8)
        # A calibration row defines the threshold itself. Rebuild that order statistic
        # in the same arithmetic for calibration, but test the fixed cut on every dev row.
        use = np.ones(len(a),dtype=bool)
        if j==0:
            use[cal] = False
        check(np.array_equal(a>recalculated[0],b>cuts[0]) and
              np.array_equal(a[use]>cuts[0],b[use]>cuts[0]), 'replay changed decision '+mask)
    return cuts,largest


def auc(sorted_real, fake):
    lo,hi = [np.searchsorted(sorted_real,fake,side=s) for s in ('left','right')]
    return (lo+hi).mean()/(2*len(sorted_real))


def evaluate(z, semantic, thresholds_, labels, bins, report, audit):
    """Direct ID counts, ties at the 100th largest negative, and within-motion concordance."""
    audit.compare('threshold',thresholds_,report['cuts'])
    pos,secondary = z>thresholds_[0],z>thresholds_[1]
    real = labels==REAL
    ref = np.sort(z[real])
    value = ref[-100]
    alpha = (100-(ref>value).sum())/(ref==value).sum()
    strata = [np.sort(z[real & (bins==k)]) for k in range(10)]
    check(all(len(q)>0 for q in strata),'empty real bin')
    for name,q in [('low',real & (bins==0)),('other',real & (bins!=0))]:
        audit.compare('counts',[q.sum(),pos[q].sum()],[report[name+'_n'],report[name+'_fp']],0)
    by_group = {}
    for g in (REAL,SEEN,*HELD,MIX):
        idx = labels==g
        h = report['source'][g]
        counts = dict(n=idx.sum(),hits=pos[idx].sum(),hits1=secondary[idx].sum(),
                      probe_only=(pos[idx]&~semantic[idx]).sum(),semantic_only=(~pos[idx]&semantic[idx]).sum())
        audit.compare('counts',list(counts.values()),[h[k] for k in counts],0)
        metrics = dict(rate=pos[idx].mean(),rate1=secondary[idx].mean())
        if g!=REAL:
            within = 0.
            for k,real_scores in enumerate(strata):
                group = z[idx & (bins==k)]
                if len(group):
                    within += len(group)*auc(real_scores,group)
            metrics.update(auc=auc(ref,z[idx]), equal=((z[idx]>value)+alpha*(z[idx]==value)).mean())
            if g in HELD:
                metrics['within'] = within/idx.sum()
            elif g==SEEN:
                audit.compare('metrics',within/idx.sum(),report['seen_within'])
        audit.compare('metrics',list(metrics.values()),[h[k] for k in metrics])
        by_group[g] = metrics
    def avg(field, groups=HELD):
        return np.mean([by_group[g][field] for g in groups])
    worst = min(HELD,key=lambda g:by_group[g]['rate'])
    check(report['worst']==worst,'weakest source')
    observed = dict(fpr=by_group[REAL]['rate'],fpr1=by_group[REAL]['rate1'],recall=avg('rate'),
                    eq=avg('equal'),auc=avg('auc'),within=avg('within'),recall1=avg('rate1'),
                    seen=by_group[SEEN]['rate'],mixed=by_group[MIX]['rate'],worst_recall=by_group[worst]['rate'],
                    no_sora=avg('rate',HELD[:-1]),ten=avg('rate',(*HELD,MIX)))
    audit.compare('metrics',list(observed.values()),[report[k] for k in observed])
    return pos==(labels!=REAL)


def transfers(before, after, groups, report, audit):
    code = 2*before.astype(int)+after
    for group in (REAL,SEEN,*HELD,MIX):
        c = np.bincount(code[groups==group],minlength=4)
        names = ('both_wrong','corrected','added_error','both_correct','n')
        audit.compare('transitions',np.r_[c,c.sum()],[report[group][k] for k in names],0)


def intervals(scores, cal, paired, labels, ancestors, report, audit):
    """Draw repeated indices directly, never using frequencies, weights, or weighted quantiles."""
    rng = np.random.default_rng(SPEC['b']['rng'])
    n = SPEC['b']['resamples']
    ordered = lambda ix:ix[np.argsort(ancestors[ix])]
    groups = [ordered(paired[labels[paired]==g]) for g in (REAL,*HELD)]
    draws = [rng.integers(len(q),size=(n,len(q))).astype(np.int16) for q in groups]
    c = ordered(cal)
    sample = rng.integers(len(c),size=(n,len(c)))
    inv = np.full(len(labels),-1)
    inv[paired] = np.arange(len(paired))
    rates = {}
    for mask in MASKS:
        free(OUT)
        a,b = scores['clean_'+mask], scores['crf_'+mask]
        cutoff = thresholds(a[c])[0]
        changed = np.partition(a[c][sample], -51, axis=1)[:,-51].copy()
        vals = np.empty((3,len(groups),2,n+1))
        for j,(ix,draw) in enumerate(zip(groups,draws)):
            for v,z in enumerate([a[ix],b[inv[ix]]]):
                vals[v,j,:,0] = (z>cutoff).mean()
                for off in range(0,n,256):
                    stop = min(off+256,n)
                    resampled = z[draw[off:stop]]
                    part = vals[v,j,:,off+1:stop+1]
                    part[0] = (resampled>cutoff).mean(axis=1)
                    part[1] = (resampled>changed[off:stop,None]).mean(axis=1)
        vals[2] = vals[1]-vals[0]
        rates[mask] = vals
    for pair in PAIRS:
        a,b = pair.split('-')
        rates[pair] = rates[a]-rates[b]
    check(set(rates)==set(report),'contrast keys')
    for key,table in rates.items():
        for v,panel in enumerate(PANELS):
            estimates = report[key][panel]
            for metric,z in [('recall',table[v,1:]),('fpr',table[v,:1])]:
                row = estimates[metric]
                p = z[:,0,0]
                audit.compare('points',p.mean(),row['point'])
                if metric=='recall':
                    audit.compare('points',p,[row['source'][g] for g in HELD])
                    audit.compare('points',[np.delete(p,j).mean() for j in range(len(p))],
                                  [row['without_source'][g] for g in HELD])
                for j,mode in enumerate(('frozen','recalibrated')):
                    ends = np.quantile(z[:,j,1:].mean(axis=0),[.025,.975])
                    audit.compare('bounds',ends,row[mode])


def run():
    v,manifest = inputs()
    audit = Audit()
    rows,clean = load_material()
    crf = torch.load(DATA/'crf32.pt',weights_only=True,map_location='cpu',mmap=True)
    with np.load(OUT/'scores.npz',allow_pickle=False) as z:
        scores = {k:z[k] for k in z.files}
    labels,train,cal,dev,paired,bins,ancestors = coordinates(rows,crf['rows'],scores,manifest)
    x,y = features(clean),features(crf)
    print('independently reconstructed maps',x.shape,y.shape,flush=True)
    refs = read(REF.with_suffix('.json'))['model']
    sem = [project(pack['video'].numpy(),refs['semantic']) for pack in (clean,crf)]
    with np.load(REF,allow_pickle=False) as base:
        check(np.array_equal(scores['sample_id'],base['sample_id']),'reference IDs')
        audit.compare('anchor',sem[0],base['semantic_logit'],1e-8)
        audit.compare('anchor',scores['clean_111'],base['statistics_logit'],1e-8)
    audit.compare('anchor',scores['crf_111'],project(y,refs['statistics']),1e-8)
    semcut = thresholds(sem[0][cal])[0]
    models, summaries = [read(OUT/(k+'.json')) for k in ('models','summary')]
    check(set(models)==set(summaries)==set(MASKS) and HELD[-1]=='Sora','seven subsets')
    gradients = {}
    for mask in MASKS:
        result = summaries[mask]
        cuts,gradients[mask] = fit_checks(mask,x,y,train,cal,labels,models[mask],result,scores,audit)
        correct = {}
        for key,idx in [('clean',dev),('clean_crf32',paired),('crf32',paired)]:
            if key=='crf32':
                z,head = scores['crf_'+mask],sem[1]
            else:
                z,head = scores['clean_'+mask][idx],sem[0][idx]
            correct[key] = evaluate(z,head>semcut,cuts,labels[idx],bins[idx],result[key],audit)
        transfers(correct['clean_crf32'],correct['crf32'],labels[paired],result['transitions'],audit)
        print('checked',mask,'gradient',gradients[mask],flush=True)
    intervals(scores,cal,paired,labels,ancestors,read(OUT/'intervals.json'),audit)
    check(inputs()[0]==v and not torch.cuda.is_initialized(),'audit identity')
    free(OUT)
    payload = dict(**v,verified=True,checked=dict(audit.checked),max_error=dict(audit.errors),
                   max_abs_grad=gradients,n_clean=len(x),n_crf=len(y),draws=SPEC['b']['resamples'],
                   method='NumPy map moments, unpenalized intercept, direct repeated ancestor draws')
    pin(OUT/'independent.json',payload)
    print('verified',payload['checked'],payload['max_error'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    free(OUT)
    with lock_new(OUT/'independent.lock'):
        run()
