"""Frozen swap analysis. All contrasts stay paired across samples, arms and seeds."""
from collections import Counter
import numpy as np

from swap import CELLS, OUT, ROOT, SPEC, TRAIN, check, free, pin, read, sha, version
from material import load_material, name
from paired import HELD, REAL, SEEDS, SOURCES, subsets
from rates import cutoffs, auc
from score import multiplicities
from cache import id_hash

KEYS = SPEC['order']
ARMS = SPEC['arms']
GROUPS = (*SOURCES, 'low', 'other')
CONTRASTS = {
    'pixel': (-1,1,0,0), 'trajectory': (-1,0,1,0), 'interaction': (1,-1,-1,1),
    'total': (-1,0,0,1), 'pixel_after': (0,0,-1,1), 'trajectory_after': (0,-1,0,1),
    'pixel_minus_trajectory': (0,1,-1,0),
}


def contrasts(x):
    z = {k:x[...,i] for i,k in enumerate(KEYS)}
    z.update({k:x @ np.array(c,dtype=float) for k,c in CONTRASTS.items()})
    check(np.allclose(z['total'],z['pixel']+z['trajectory']+z['interaction'],atol=1e-12,rtol=0),
          'contrast accounting')
    return z


def comparisons(x):
    vals = dict(zip(ARMS,x))
    vals.update({'SD-OD':vals['SD']-vals['OD'], 'SD-SF':vals['SD']-vals['SF']})
    return vals


def group_stats(z, y, is_real):
    correct = y != is_real
    base = correct[:,:1]
    count = lambda x:x.sum(0).tolist()
    return dict(n=len(z),hits=count(y),margin=z.mean(0).tolist(),added_error=count(base&~correct),
                corrected=count(~base&correct),both_wrong=count(~base&~correct),both_correct=count(base&correct))


def load_scores():
    import torch
    torch.set_num_threads(2)
    rec = read(OUT/'receipt.json')
    v = read(OUT/'version.json')
    current = version()
    check(rec['verified'] and all(rec[k]==val for k,val in v.items()) and
          all(v[k]==current[k] for k in ('plan','config','run','parents')) and
          sha(OUT/'baseline.json')==rec['baseline'] and rec['panel']==read(OUT/'panel.json'), 'receipt')
    rows,_ = load_material()
    sets = subsets(rows)
    ids = sorted(set(sets['scale320']) & set(sets['crf32']))
    labels = np.array([name(rows[i]) for i in ids])
    ancestors = np.array([rows[i]['ancestor_id'] for i in ids])
    check(len(ids)==len(set(ancestors))==SPEC['n'] and id_hash(ids)==rec['panel']['panel'] and
          Counter(labels)==rec['panel']['counts'], 'panel mismatch')
    mask = {g:labels==g for g in SOURCES}
    low = np.array([rows[i]['mean_motion']<=SPEC['motion_lte'] for i in ids])
    mask.update(low=mask[REAL]&low,other=mask[REAL]&~low)
    check(mask['low'].sum()==rec['panel']['n_low'] and np.array_equal(mask['low']|mask['other'],mask[REAL]), 'motion')
    margin = np.empty((len(ARMS),len(SEEDS),len(ids),4))
    decisions = np.empty_like(margin,dtype=bool)
    report = {}
    for seed,arm in CELLS:
        key = f'{seed}-{arm}'
        entry = rec['endpoints'][key]
        f = OUT/'predictions'/(key+'.npz')
        check(sha(f)==entry['sha256'],'prediction checksum')
        with np.load(f,allow_pickle=False) as data:
            check(data['sample_id'].tolist()==ids and np.array_equal(data['ancestor_id'],ancestors), 'row order')
            mat = np.column_stack([data[k] for k in KEYS]).astype(float)
        check(mat.shape==(len(ids),4) and np.isfinite(mat).all(),'score matrix')
        folder = TRAIN/f'seed{seed}'/arm
        model = entry['model']
        for k,view in [('00','clean'),('11','crf32')]:
            path = folder/(view+'.npz')
            check(sha(path)==model['original'][k], 'parent prediction')
            with np.load(path,allow_pickle=False) as data:
                score = dict(zip(data['sample_id'].tolist(),data['logit'].tolist()))
            if k=='00':
                cal = np.array([score[i] for i in sets['calibration']])
                threshold = float(cutoffs(cal)[0])
                sd = float(cal.std())
                check(threshold==model['threshold'] and sd==model['sd']>0, 'frozen cut')
            v0 = np.array([score[i] for i in ids])
            v1 = mat[:,KEYS.index(k)]
            check(np.max(np.abs(v0-v1))<SPEC['max_abs_exclusive'] and
                  np.array_equal(v0>threshold,v1>threshold), 'endpoint mismatch')
        z = (mat-threshold)/sd
        pred = mat>threshold
        ix = ARMS.index(arm),SEEDS.index(seed)
        margin[ix], decisions[ix] = z,pred
        groups = {g:group_stats(z[m],pred[m],g in (REAL,'low','other')) for g,m in mask.items()}
        tail = np.sort(z[mask[REAL]],axis=0)[-SPEC['real_rank_desc']]
        # Secondary ranking diagnostic; frozen decisions remain untouched.
        ranking = {g:[auc(z[mask[REAL],j],z[mask[g],j]) for j in range(4)] for g in HELD}
        report[key] = dict(threshold=threshold,sd=sd,tail=tail.tolist(),groups=groups,auc=ranking)
    return report,margin,decisions,ancestors,mask


def summarize(margin,decisions,ancestors,mask):
    n = SPEC['resamples']
    rng = np.random.default_rng(SPEC['rng'])
    groups = [REAL,*HELD]
    # [unresampled + bootstrap, arm, seed, source, score/positive rate, combination]
    mats = np.stack((margin,decisions),axis=-2)
    arr = np.empty((n+1,len(ARMS),len(SEEDS),len(groups),2,4))
    tail = np.empty((n+1,len(ARMS),len(SEEDS),4))
    for i,g in enumerate(groups):
        pick = np.flatnonzero(mask[g])
        ids = pick[np.argsort(ancestors[pick])]
        count = len(ids)
        w = np.vstack((np.ones((1,count),dtype=np.uint8),multiplicities(rng,n,count)))
        values = np.moveaxis(mats[:,:,ids],2,0)
        means = w.astype(float) @ values.reshape(count,-1) / count
        arr[:,:,:,i] = means.reshape((n+1,*values.shape[1:]))
        if g==REAL:
            for a,s,j in np.ndindex(len(ARMS),len(SEEDS),4):
                x = values[:,a,s,0,j]
                order = np.argsort(-x)
                rank = np.cumsum(w[:,order],axis=1,dtype=np.uint16)
                ind = np.argmax(rank>=SPEC['real_rank_desc'],axis=1)
                tail[:,a,s,j] = x[order[ind]]
    freq = np.vstack((np.ones((1,len(SEEDS))),multiplicities(rng,n,len(SEEDS))))/len(SEEDS)
    metrics = dict(recall=arr[:,:,:,1:,1],margin=arr[:,:,:,1:,0],
                   fpr=arr[:,:,:,:1,1],real_margin=arr[:,:,:,:1,0],tail=tail[:,:,:,None,:])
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
    cells,margin,decision,ancestors,mask = load_scores()
    estimates = summarize(margin,decision,ancestors,mask)
    files = {}
    for key,obj in [('estimates',estimates),('cells',cells)]:
        path = OUT/(key+'.json')
        pin(path,obj)
        files[key] = sha(path)
    pin(OUT/'statistics.json',dict(**version(),verified=True,receipt=sha(OUT/'receipt.json'),files=files,
                                   order=KEYS,draws=SPEC['resamples'],rng=SPEC['rng']))
    for key,metrics in estimates.items():
        print(key,{m:[round(metrics[m][k]['point'],6) for k in KEYS] for m in metrics})


if __name__=='__main__':
    main()
