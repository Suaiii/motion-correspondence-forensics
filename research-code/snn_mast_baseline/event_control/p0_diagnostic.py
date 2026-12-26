"""Conditional overlap diagnostics on frozen, previously exposed predictions only."""
import numpy as np
import torch
from p0_support import Inputs, check, digest, lines, read, support, write


BASE = ['D', 'F', 'Z', 'sem'] + [f'{k}_shift{j}' for k in 'DF' for j in range(3)]
NAMES = BASE + ['mixD','mixF','mixZ']
VIEWS = ('clean','crf32')
MEASURES = ('recall','fpr','within_auc','recall1','fpr1')


def load(io, rows):
    """Join by ID including semantic video features and verify parent H264 scores."""
    co = {x['sample_id']:x for x in lines(io.seal(io.data/'cohort.jsonl','cohort'))}
    cal = sorted(i for i,r in co.items() if r['split']=='calibration')
    dev = [x['id'] for x in rows]
    check(len(cal)==1000 and all(co[i]['label']==0 for i in cal) and len(set(dev))==8876 and
          all(co[x['id']]['split']=='development_test' and (co[x['id']]['generator'] or co[x['id']]['real_source'])==x['name'] for x in rows),'role')
    z = torch.load(io.seal(io.data/'crf32.pt','crf32'), weights_only=True, mmap=True, map_location='cpu')
    cids = [x['sample_id'] for x in z['rows']]
    check(len(set(cids))==len(cids)==10544 and set(dev)<=set(cids),'crf32 population')
    for x in z['rows']:
        r = co[x['sample_id']]
        check(all(r[k]==x[k] for k in ('ancestor_id','native_pts','split','label','generator','real_source')),'crf identity')
    model = read(io.seal(io.prev/'inference/trace_v1.json','model'))
    mu, sd, w = map(np.asarray,model['semantic'])
    sc = np.sum((z['video'].numpy()-mu)/sd*w[:-1],axis=-1)+w[-1]
    with np.load(io.seal(io.runs/io.cfg['materials']/'eval/refs/refs.npz','refs'), allow_pickle=False) as archive:
        sem = dict(zip(archive['sample_id'],archive['semantic_logit'],strict=True))
    check(set(sem)==set(co),'clean semantic ids')
    tables = {}
    for name in ('balance1','align1'):
        with np.load(io.seal(io.prev/name/'scores.npz',name),allow_pickle=False) as archive:
            tables[name] = {k:archive[k] for k in archive.files if 'replay' not in k and
                            (k in ('ids','cids') or any(x in k for x in ('_RPX_', '_shift', '_trace_rare_')))}
    b,a = tables['balance1'],tables['align1']
    check(all(np.array_equal(b[k],a[k]) for k in ('ids','cids')) and b['cids'].tolist()==cids and
          set(b['ids'])==set(co) and len(b['ids'])==len(co),'score ids')
    views = []
    for v,ids in zip(VIEWS,('ids','cids')):
        pos = {k:j for j,k in enumerate(b[ids])}
        raw = {k:b[k+'_trace_rare_'+v] for k in 'DFZ'}
        raw['sem'] = np.array([sem[i] for i in b[ids]]) if v=='clean' else sc
        for head, key in (('D','D17'),('F','F')):
            check(np.array_equal(raw[head], a[key+'_RPX_'+v]), 'parent mismatch')
            for j in range(3):
                raw[head+'_shift'+str(j)] = a[key+'_shift'+str(j)+'_'+v]
        full = np.column_stack([raw[k] for k in BASE])
        check(np.isfinite(full).all(), 'nonfinite')
        if v=='clean':
            cv = full[[pos[i] for i in cal]]
        views.append(full[[pos[i] for i in dev]])
    return cv,np.stack(views,axis=1),model['cuts']


def calibrated(cal, raw, ranks):
    mu = cal[:,:4].mean(0)
    sd = cal[:,:4].std(0)
    check(np.min(sd)>0,'constant calibration')

    def fuse(data):
        q = (data[...,:4]-mu)/sd
        return np.concatenate((data,(q[...,:3]+q[...,3:4])/2),axis=-1)

    return fuse(raw),np.sort(fuse(cal),axis=0)[[-n for n in ranks]]


def transform(values):
    """Linear contrasts after evaluation, not scores pooled before thresholding."""
    x = {k:values[...,j] for j,k in enumerate(NAMES)}
    for k in 'DF':
        x[k+'_shift'] = sum(x[k+'_shift'+str(j)] for j in range(3))/3
        x[k+'_align'] = x[k]-x[k+'_shift']
    x['align_interaction'] = x['D_align']-x['F_align']
    for a,b in [('D','F'),('D','Z'),('mixD','sem'),('mixF','sem'),('mixD','mixF'),('mixD','mixZ')]:
        x[a+'-'+b] = x[a]-x[b]
    return x


def matched_auc(scores,r,f):
    out = np.empty_like(scores[0])
    for j in range(out.shape[0]):
        for k in range(out.shape[1]):
            reals = np.sort(scores[r,j,k])
            fake = scores[f,j,k]
            out[j,k] = np.mean(np.searchsorted(reals,fake,'left')+np.searchsorted(reals,fake,'right'))/(2*len(reals))
    return out


def displayed(points):
    if not len(points):
        return None
    by_model = transform(points)
    return {k:{v:dict(zip(MEASURES, map(float,view))) for v,view in zip(
        (*VIEWS,'crf32_minus_clean'),(x[0],x[1],x[1]-x[0]))} for k,x in by_model.items()}


def point(pools, scores, cuts):
    if not pools:
        return dict(macro=None, by_source={})
    hits = scores > cuts[0]
    low = scores > cuts[1]
    summary = {}
    for s,cells in pools.items():
        a = np.zeros((2,len(MEASURES),len(NAMES)))
        for r,f,m in cells:
            a += m*np.stack((hits[f].mean(0),hits[r].mean(0),matched_auc(scores,r,f),
                             low[f].mean(0),low[r].mean(0)), axis=1)
        summary[s] = a
    return dict(macro=displayed(np.mean(list(summary.values()),axis=0)),
                by_source={k:displayed(v) for k,v in summary.items()})


def verify(io, points, cuts, saved):
    for k, n in [('temporal','D'),('semantic','sem'),('fusion','mixD')]:
        check(np.max(np.abs(cuts[:,NAMES.index(n)]-saved[k])) < 1e-10, 'packaged cuts')
    z,t = points['macro'], points['by_source']
    reports = {}
    for k in ('balance1/summary','balance1/fused','align1/summary'):
        file = io.seal(io.prev/(k+'.json'))
        folder,f = k.split('/')
        check(digest(file)==read(io.seal(io.prev/folder/'receipt.json'))['files'][f], 'old results hash')
        reports[k] = read(file)
    errors = []
    for k in NAMES:
        if '_shift' in k:
            q = reports['align1/summary'][k.replace('D_', 'D17_')]
        elif k.startswith('mix') or k=='sem':
            q = reports['balance1/fused']['semantic' if k=='sem' else k[-1]+'_trace_rare']
        else:
            q = reports['balance1/summary'][k+'_trace_rare']
        for v in VIEWS:
            for m in MEASURES:
                errors.append(abs(z[k][v][m]-q[v]['auc' if m=='within_auc' else m]))
            for s in t:
                for m,key in [('recall','rate'),('recall1','rate1'),('within_auc','auc')]:
                    errors.append(abs(t[s][k][v][m]-q[v]['source'][s][key]))
    check(max(errors)<1e-10, 'prior values '+str(max(errors)))
    return dict(n=len(errors),max_abs=max(errors))


def weights(pools, draw):
    """Pool matched fake/real weights across sources, sharing ancestor multipliers."""
    out = np.zeros((2,len(draw)))
    for cells in pools.values():
        for r,f,m in cells:
            for t,ix in enumerate((f,r)):
                sample = draw[ix]
                out[t,ix] += sample*(m/len(pools)/sample.sum())
    check(np.max(np.abs(out.sum(axis=1)-1)) < 1e-10, 'bootstrap mass')
    return out


def resample(io, groups, cv, raw, scores, cuts, points):
    levels = list(groups)
    n = io.cfg['draws']
    cfg = io.cfg
    rng = np.random.default_rng(cfg['seed'])
    fixed = (scores>cuts[0]).reshape(len(scores),-1).astype(float)
    out = np.empty((n,2,len(levels),2,2,len(NAMES)))
    for j in range(-1,n):
        mult = rng.exponential(1.,len(scores)) if j>=0 else np.ones(len(scores))
        selector = rng.integers(len(cv),size=len(cv)) if j>=0 else np.arange(len(cv))
        w = np.stack([weights(pool,mult) for pool in groups.values()])
        recomputed, th = calibrated(cv[selector],raw,cfg['ranks'])
        y = (recomputed>th[0]).reshape(len(scores),-1).astype(float)
        z = np.stack([w@fixed,w@y]).reshape(out.shape[1:])
        if j<0:
            for l,level in enumerate(levels):
                for m,key in enumerate(('recall','fpr')):
                    for v,view in enumerate(VIEWS):
                        for a,name in enumerate(NAMES):
                            x = points[level]['macro'][name][view][key]
                            check(np.max(np.abs(z[:,l,m,v,a]-x))<1e-10,'weighted point')
            continue
        out[j] = z
        if (j+1)%500==0:
            print('resampled',j+1,flush=True)
    check(np.isfinite(out).all(),'bootstrap finite')
    by_model = transform(out)
    result = {}
    for l,level in enumerate(levels):
        result[level] = {}
        for k,values in by_model.items():
            per_view = {}
            for j,view in enumerate((*VIEWS,'crf32_minus_clean')):
                per_metric = {}
                for m,metric in enumerate(('recall','fpr')):
                    x = values[:,:,l,m]
                    t = x[:,:,j] if j<2 else x[:,:,1]-x[:,:,0]
                    bands = np.quantile(t,[.025,.975],axis=0).T.tolist()
                    per_metric[metric] = dict(fixed=bands[0],recal=bands[1])
                per_view[view] = per_metric
            result[level][k] = per_view
    return result


def main():
    io = Inputs()
    inv = io.out.parent/'inventory1'
    check(digest(inv/'receipt.json')=='509061ccb922b73b01fd2953d2380a010fc833944cb0504b15804f218a49b027','inventory seal')
    r = read(io.seal(inv/'receipt.json'))
    check(r['config']==digest(io.args.spec/'run.json') and r['plan']==digest(io.args.spec/'PLAN.md') and
          r['script']==digest(io.args.spec.parents[3]/'research-code/snn_mast_baseline/event_control/p0_support.py'), 'locked protocol')
    for name,h in r['files'].items():
        check(digest(io.seal(inv/(name+'.json')))==h,'inventory file '+name)
    check(not read(inv/'inventory.json')['inventory']['registered_eligibility']['approved'], 'no fallback')
    rows, meta = read(inv/'subjects.json'),read(inv/'support.json')
    cv,raw,saved = load(io,rows)
    scores,cuts = calibrated(cv,raw,io.cfg['ranks'])
    points, groups = {}, {}
    for level in io.cfg['levels']:
        q,pools = support(rows,io.cfg,level)
        check(q==meta[level], 'same subjects')
        points[level] = point(pools,scores,cuts)
        if len(pools)<len(io.cfg['source_names']) and pools:
            _,control = support(rows,io.cfg,'unconditional',list(pools))
            points[level]['same_sources_unrestricted'] = point(control,scores,cuts)['macro']
        if q['uncertainty']:
            groups[level] = pools
    previous = verify(io,points['unconditional'],cuts,saved)
    print('confirmed',previous,flush=True)
    files = {'points':write(io.out/'points.json',points)}
    intervals = resample(io,groups,cv,raw,scores,cuts,points)
    files['intervals'] = write(io.out/'intervals.json',intervals)
    print(io.finish(files, check=previous, bootstrapped=list(groups),
        exposure='matched development only; no independent gate evaluated', draws=io.cfg['draws']))


if __name__ == '__main__':
    main()
