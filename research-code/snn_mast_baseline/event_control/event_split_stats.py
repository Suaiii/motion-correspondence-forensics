"""Frozen effects of R and D at each X background; all comparisons are paired."""
from collections import Counter
import numpy as np

from event_split import ORDER, OUT, SPEC, REUSE, NEW, version, parent_values, swap
from common import check, free, pin, read, sha
from cache import id_hash
from material import name, load_material
from paired import HELD, REAL, SEEDS, SOURCES, subsets
from rates import cutoffs, evaluate
from score import multiplicities
from swap_stats import group_stats, comparisons, ARMS


def load_scores():
    v = version()
    r = read(OUT/'a_receipt.json')
    old = read(swap.OUT/'receipt.json')
    base = read(OUT/'a_baseline.json')
    check(r['verified'] and not r['training'] and not r['refit'] and
          r['order']==ORDER and r['panel']==old['panel'] and
          all(r[k]==val for k,val in v.items() if k not in ('archive','commit')) and
          all(r[k]==val for k,val in read(OUT/'a_version.json').items()) and
          sha(OUT/'a_baseline.json')==r['baseline'] and SPEC['arms']==ARMS, 'A seals')
    rows,_ = load_material()
    sets = subsets(rows)
    ids = sorted(set(sets['scale320']) & set(sets['crf32']))
    labels = np.array([name(rows[i]) for i in ids])
    ancestors = np.array([rows[i]['ancestor_id'] for i in ids])
    check(len(ids)==len(set(ancestors))==SPEC['n'] and id_hash(ids)==r['panel']['panel'] and
          Counter(labels)==r['panel']['counts'], 'panel mismatch')
    mask = {g:labels==g for g in SOURCES}
    low = np.array([rows[i]['mean_motion']<=SPEC['motion_lte'] for i in ids])
    mask.update(low=mask[REAL]&low,other=mask[REAL]&~low,held=np.isin(labels,HELD))
    check(mask['low'].sum()==r['panel']['n_low'] and mask[REAL].sum()==SPEC['real_n'] and
          mask['held'].sum()==SPEC['held_n'], 'denominators')
    z = np.empty((len(ARMS),len(SEEDS),len(ids),len(ORDER)))
    calls = np.empty_like(z,dtype=bool)
    report = {}
    for seed,arm in swap.CELLS:
        k = f'{seed}-{arm}'
        e = r['endpoints'][k]
        ref = old['endpoints'][k]
        m = e['model']
        check(m==ref['model'] and ref['sha256']==e['parent_sha256'] and
              all(e[t]==val for t,val in base[k].items()) and set(e['checks'])=={'000','111'} and
              set(e['mixed_checks'])==set(NEW), 'baseline '+k)
        for test in {**e['checks'],**e['mixed_checks']}.values():
            check(test['n']==len(ids) and test['max_abs']<SPEC['max_abs_exclusive'] and test['flips']==0,'replay')
        path = OUT/'predictions'/(k+'.npz')
        check(sha(path)==e['sha256'],'scores '+k)
        with np.load(path,allow_pickle=False) as data:
            check(data['sample_id'].tolist()==ids and np.array_equal(data['ancestor_id'],ancestors), 'ID')
            mat = np.column_stack([data[j] for j in ORDER])
        check(mat.shape==(len(ids),8) and mat.dtype==np.float32 and np.isfinite(mat).all(),'values')
        for j,s in parent_values(k,np.asarray(ids),ancestors,ref).items():
            check(np.array_equal(s,mat[:,ORDER.index(j)]),'reuse '+j)
        path = swap.TRAIN/f'seed{seed}'/arm/'clean.npz'
        check(sha(path)==m['original']['00'],'calibration source')
        with np.load(path,allow_pickle=False) as data:
            raw = dict(zip(data['sample_id'].tolist(),data['logit'].tolist()))
        cal = np.array([raw[i] for i in sets['calibration']])
        cuts = cutoffs(cal)
        check(cuts[0]==m['threshold'] and cal.std()==m['sd']>0, 'frozen parameters')
        ix = ARMS.index(arm),SEEDS.index(seed)
        z[ix] = (mat.astype(float)-cuts[0])/m['sd']
        calls[ix] = mat>cuts[0]
        groups = {g:group_stats(z[ix][ms],calls[ix][ms],g in (REAL,'low','other')) for g,ms in mask.items()}
        summaries = [evaluate(col,labels,cuts) for col in mat.T]
        for g in HELD:
            for field in ('auc','equal'):
                groups[g][field] = [v['source'][g][field] for v in summaries]
        metrics = {f:[v[f] for v in summaries] for f in ('auc','eq','recall','fpr','seen','mixed')}
        report[k] = dict(threshold=m['threshold'],sd=m['sd'],groups=groups,**metrics)
    return report,z,calls,ancestors,mask,ids


def contrasts(x):
    z = {k:x[...,i] for i,k in enumerate(ORDER)}
    z['total'] = z['111']-z['000']
    for t in '01':
        u,r,d,v = [z[k+t] for k in ('00','10','01','11')]
        # The two operation orders have the same between-group difference, r-d.
        values = dict(R=r-u, D=d-u, R_after_D=v-d, D_after_R=v-r,
                      interaction=v-r-d+u, diff=r-d, pixels=v-u,
                      R_avg=((r-u)+(v-d))/2, D_avg=((d-u)+(v-r))/2)
        check(np.allclose(values['R_avg']+values['D_avg'],v-u,atol=1e-12,rtol=0),'path sum')
        z.update({f'x{t}_{k}':v for k,v in values.items()})
    return z


def counts(y, background):
    a = {k:y[...,j] for j,k in enumerate(ORDER)}
    if background=='full':
        start,end,rin,rback,din,dback = ('000','111','100','011','010','101')
    else:
        start,end,rin,rback,din,dback = [k+background for k in ('00','11','10','01','01','10')]
    lost = a[start]&~a[end]
    r,d = ~a[rin],~a[din]
    rb,db = a[rback],a[dback]
    both_r,both_d = r&rb,d&db
    events = dict(lost=lost,R_in=r,R_back=rb,R_both=both_r,D_in=d,D_back=db,D_both=both_d,
                  shared=both_r&both_d,neither=~both_r&~both_d,only_R=both_r&~both_d,
                  only_D=both_d&~both_r,neither_in=~r&~d,both_in=r&d,neither_back=~rb&~db,both_back=rb&db)
    out = {k:int((v&lost).sum()) for k,v in events.items()}
    check(sum(out[t] for t in ('only_R','only_D','shared','neither'))==out['lost'],'lost ledger')
    out.update(n=int(a[start].size),persistent=int((~a[start]&~a[end]).sum()),
               corrected=int((~a[start]&a[end]).sum()),retained=int((a[start]&a[end]).sum()))
    return out


def ledger(calls,mask):
    result = {}
    for arm,a in zip(ARMS,calls):
        result[arm] = {}
        for bg in ('full','0','1'):
            block = {'all':counts(a[:,mask['held']],bg)}
            block['seed'] = {str(s):counts(y[mask['held']],bg) for s,y in zip(SEEDS,a)}
            block['source'] = {g:counts(a[:,mask[g]],bg) for g in HELD}
            for key in ('seed','source'):
                check(all(sum(z[k] for z in block[key].values())==v for k,v in block['all'].items()),'ledger')
            result[arm][bg] = block
    return result


def summarize(margin,decisions,ancestors,mask):
    n = SPEC['resamples']
    rng = np.random.default_rng(SPEC['rng'])
    groups = [REAL,*HELD]
    # [unresampled + bootstrap, arm, seed, source, score/positive rate, combination]
    mats = np.stack((margin,decisions),axis=-2)
    arr = np.empty((n+1,len(ARMS),len(SEEDS),len(groups),2,len(ORDER)))
    for i,g in enumerate(groups):
        pick = np.flatnonzero(mask[g])
        ids = pick[np.argsort(ancestors[pick])]
        count = len(ids)
        w = np.vstack((np.ones((1,count),dtype=np.uint8),multiplicities(rng,n,count)))
        values = np.moveaxis(mats[:,:,ids],2,0)
        means = w.astype(float) @ values.reshape(count,-1) / count
        arr[:,:,:,i] = means.reshape((n+1,*values.shape[1:]))
    freq = np.vstack((np.ones((1,len(SEEDS))),multiplicities(rng,n,len(SEEDS))))/len(SEEDS)
    metrics = dict(recall=arr[:,:,:,1:,1],margin=arr[:,:,:,1:,0],
                   fpr=arr[:,:,:,:1,1],real_margin=arr[:,:,:,:1,0])
    result = {}
    for metric,arr0 in metrics.items():
        seq = np.einsum('dasgf,ds->adgf',arr0,freq).mean(2)
        point = comparisons(arr0[0])
        for key,all_values in comparisons(seq).items():
            base = point[key]
            cells = {}
            trace = contrasts(base)
            for k,series in contrasts(all_values).items():
                value = trace[k]
                avg = value.mean()
                check(abs(series[0]-avg)<1e-12,'reduction order')
                item = dict(point=float(avg),ci=np.percentile(series[1:],[2.5,97.5]).tolist(),
                            seed=value.mean(1).tolist(),without_seed=((value.sum()-value.sum(1))/
                            (value.shape[1]*(value.shape[0]-1))).tolist())
                if value.shape[1]>1:
                    by_source = value.mean(0)
                    item['source'] = dict(zip(HELD,by_source.tolist()))
                    item['without_source'] = dict(zip(HELD,((by_source.sum()-by_source)/(len(HELD)-1)).tolist()))
                cells[k] = item
            result.setdefault(key,{})[metric] = cells
    return result


def main():
    free(OUT)
    cells,z,calls,ancestors,mask,_ = load_scores()
    estimates = summarize(z,calls,ancestors,mask)
    files = {}
    for key,obj in [('a_estimates',estimates),('a_cells',cells),('a_counts',ledger(calls,mask))]:
        path = OUT/(key+'.json')
        pin(path,obj)
        files[key] = sha(path)
    pin(OUT/'a_statistics.json',dict(**version(),verified=True,receipt=sha(OUT/'a_receipt.json'),files=files,
                                     order=ORDER,draws=SPEC['resamples'],rng=SPEC['rng']))
    for key,metrics in estimates.items():
        print(key,[round(metrics['recall'][k]['point'],6) for k in ORDER])


if __name__=='__main__':
    main()
