"""Paired 1% sensitivity check from in-memory scores; never trains or updates a cutoff."""
import hashlib
import json
import numpy as np


def run(doc, rows, data):
    read = lambda key: json.loads((doc/key).read_bytes())
    cfg = read('recheck.json')
    for f, expected in cfg['anchors'].items():
        if hashlib.sha256((doc/f).read_bytes()).hexdigest()!=expected:
            raise ValueError('Mismatched anchor: '+f)
    source = read('../2026-12-25-snn-event-coding/run.json')
    names = [source['real'],*source['unseen']]
    cal = sorted(i for i,v in rows.items() if v['split']=='calibration')
    views = cfg['views']
    sem, raw = data['semantic'], data['balance1']
    scores = {v:dict(zip(raw[k],raw[cfg['candidate']+'_'+v],strict=True))
              for v,k in zip(views,('ids','cids'))}
    ids = set(scores['crf32'])
    if not (len(cal)==1000 and len(ids)==10544 and len(names)==10 and
            ids==set(sem['crf32']) and set(scores['clean'])==set(sem['clean'])==set(rows) and
            len({r['ancestor_id'] for r in rows.values()})==len(rows) and
            all(rows[i]['split']=='development_test' for i in ids)):
        raise ValueError('Cohort mismatch')
    rng = np.random.default_rng(cfg['rng'])
    n, rank = cfg['resamples'],cfg['rank']
    groups = [sorted([i for i in ids if (rows[i]['generator'] or rows[i]['real_source'])==name],
                     key=lambda i:rows[i]['ancestor_id']) for name in names]
    if len(groups[0])!=2000 or sum(map(len,groups[1:]))!=6876:
        raise ValueError('Real / unseen denominators')
    draws = [rng.integers(len(g),size=(n,len(g))).astype(np.int32) for g in groups]
    rng.integers(3,size=(n,3))  # Same random stream as coincidence1, no random refits.
    ci = rng.integers(1000,size=(n,1000))
    def matrix(view,order):
        return np.array([[sem[view][i],scores[view][i]] for i in order],np.float64)

    # Dimensions: semantic vs mix, view, source, fixed vs fresh, original + draws.
    hit = np.zeros((2,2,len(names),2,n+1))
    z = matrix('clean',cal)
    scales = np.r_[z.std(0)[None,:],z[ci].std(1)].clip(min=1e-6)
    coef = np.array([cfg['sem_weight'],1-cfg['sem_weight']])/scales
    idx = np.vstack([np.arange(1000),ci])
    # The same centering offset cancels between each score and its threshold.
    cuts = np.stack([np.partition(values,-rank,axis=1)[:,-rank] for values in
                     [z[idx,0],np.einsum('bc,btc->bt',coef,z[idx])]])
    for j,v in enumerate(views):
        for k,(g,draw) in enumerate(zip(groups,draws)):
            x = matrix(v,g)
            flag = np.stack([x[:,0],x@coef[0]])>cuts[:,0,None]
            hit[:,j,k,:,0] = flag.mean(1)[:,None]
            hit[:,j,k,0,1:] = flag[:,draw].mean(-1)
            for start in range(0,n,96):
                end = min(n,start+96)
                sample = x[draw[start:end]]
                sl = slice(start+1,end+1)
                mix = np.einsum('bc,btc->bt',coef[sl],sample)
                hit[:,j,k,1,sl] = (np.stack([sample[:,:,0],mix])>cuts[:,sl,None]).mean(2)
    def result(x):
        q = np.percentile(x[:,1:],[2.5,97.5],axis=1).T.tolist()
        return dict(point=float(x[0,0]),frozen=q[0],recalibrated=q[1])
    def summarize(a):
        return {v:dict(fpr=result(x[0]),recall=result(x[1:].mean(0))) for v,x in zip(
            [*views,'crf32_minus_clean'],[a[0],a[1],a[1]-a[0]])}
    previous = read('coincidence1/estimates1.json')
    errors = []
    for key,values in zip(('semantic','mix_D_base'),hit):
        for v,metrics in summarize(values).items():
            for metric,record in metrics.items():
                for k,actual in record.items():
                    errors.extend(np.atleast_1d(np.abs(np.array(actual)-previous[key][v][metric][k])))
    if len(errors)!=60 or max(errors)>1e-12:
        raise ValueError(('Original level or change not reproduced',len(errors),max(errors)))
    return dict(verified=True,anchor_values=len(errors),max_abs=float(max(errors)),
                contrast='mix_D_trace_rare-semantic',target_pct=1,resamples=n,rng=cfg['rng'],
                by_view=summarize(hit[1]-hit[0]))
