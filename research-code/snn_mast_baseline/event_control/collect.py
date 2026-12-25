"""Readout interventions: sealed comparisons against unmasked scores, paired by ID."""
import numpy as np
from material import ROOT, DATA, check, free, load_material, name, pin, read, sha, snapshot
from paired import SEEDS, VIEWS, MODELS, HELD, REAL, SOURCES, endpoint, subsets, take
from rates import cutoffs

MASKS = ('empty','edge','center')


def rates(x, base, cut, labels):
    out = {}
    for g in SOURCES:
        select = labels==g
        before,after = base[select],x[select]
        y = g!=REAL
        pos = after>cut
        correct0 = (before>cut)==y
        correct1 = pos==y
        check(len(before)>0,'source absent')
        out[g] = dict(n=len(after), hits=int(pos.sum()), rate=float(pos.mean()),
                      mean_shift=float((after-before).mean()), mean_abs_shift=float(np.abs(after-before).mean()),
                      added_error=int(np.sum(correct0&~correct1)), corrected=int(np.sum(~correct0&correct1)))
        check(int((pos.sum()-(before>cut).sum())*(1 if y else -1)) ==
              out[g]['corrected']-out[g]['added_error'], 'transition accounting')
    return dict(groups=out,recall=float(np.mean([out[g]['rate'] for g in HELD])),
                fpr=out[REAL]['rate'],seen=out['pika']['rate'],mixed=out['WildScrape']['rate'])


def read_mask(s,arm,v,rows,ids,base,cut,meta,commit):
    f = ROOT/'masks'/f'seed{s}'/arm
    p = f/(v+'.npz')
    m = read(f/(v+'.ready.json'))
    k = read(ROOT/'train'/f'seed{s}'/arm/(v+'.ready.json'))
    check(m['verified'] and m['masks']==list(MASKS) and m['commit']==commit and
          m['model_commit']==k['commit'] and k['sha256']==m['unmasked_sha256'] and
          sha(p)==m['sha256']==meta['sha256'] and m['n']==meta['n']==len(ids) and all(
          k[key]==m[key] for key in ('seed','arm','view','steps','cache_sha256','state_sha256',
                                     'checkpoint_sha256','clean_sha256')),'mask seal')
    with np.load(p,allow_pickle=False) as z:
        check(z['sample_id'].tolist()==ids and z['ancestor_id'].tolist()==[rows[i]['ancestor_id'] for i in ids],
              'mask alignment')
        scores={mask:z[mask].astype(float) for mask in MASKS}
    check(all(x.shape==base.shape and np.isfinite(x).all() for x in scores.values()), 'mask scores')
    delta=float(np.max(np.abs(base-scores['empty'])))
    check(delta==m['empty_max_abs'] and delta<1e-5 and m['empty_flips']==0 and
          np.array_equal(base>cut,scores['empty']>cut),'empty readout altered decisions')
    return scores,delta


def summarize(cells):
    out={}
    for v in VIEWS:
        out[v]={}
        for arm in MODELS:
            runs = [cells[f'{s}/{arm}/{v}'] for s in SEEDS]
            report = {}
            for m in MASKS:
                item={key:float(np.mean([a[m][key] for a in runs]))
                      for key in ('recall','fpr','seen','mixed')}
                item['groups']={}
                for g in SOURCES:
                    sub=[a[m]['groups'][g] for a in runs]
                    item['groups'][g] = dict(n=sub[0]['n'],hits=[r['hits'] for r in sub],
                        lost=[r['added_error'] for r in sub],corrected=[r['corrected'] for r in sub],
                        mean_shift=float(np.mean([r['mean_shift'] for r in sub])),
                        mean_abs_shift=float(np.mean([r['mean_abs_shift'] for r in sub])))
                report[m]=item
            out[v][arm]=report
    return out


def main():
    free(ROOT)
    import torch
    torch.set_num_threads(2)
    version=snapshot()
    rows,_=load_material()
    sets=subsets(rows)
    hashes={}
    for v in VIEWS:
        m=read(DATA/(v+'.ready.json'))
        check(m['verified'] and m['view']==v and m['sha256']==sha(DATA/(v+'.pt')),'stale view')
        hashes[v]=m['sha256']
    f=ROOT/'train/control-masks.json'
    release=read(f)
    items={(x['seed'],x['arm'],x['view']):x for x in release['endpoints']}
    commit=read(ROOT/'train/control-version.json')['commit']
    check(release['verified'] and release['commit']==commit and len(items)==len(release['endpoints'])==108,
          'mask matrix incomplete')
    selections={v:sorted(set(sets['scale320'])&set(sets[v])) for v in VIEWS}
    cells={}
    errors=[]
    totals=0
    for s in SEEDS:
        for arm in MODELS:
            data,_=endpoint(s,arm,VIEWS,hashes,sets)
            cut=cutoffs(take(data['clean'],sets['calibration']))[0]
            for v,ids in selections.items():
                base=take(data[v],ids)
                scores,err=read_mask(s,arm,v,rows,ids,base,cut,items[s,arm,v],commit)
                errors.append(err)
                totals+=len(ids)
                labels=np.array([name(rows[i]) for i in ids])
                cells[f'{s}/{arm}/{v}']={k:rates(x,scores['empty'],cut,labels) for k,x in scores.items()}
    summary=summarize(cells)
    deltas={}
    for v in VIEWS:
        for a,b in [('TD','SD'),('TC','SC'),('TF','SF'),('TD','OD')]:
            deltas[f'{v}/{a}-{b}']={m:{k:summary[v][a][m][k]-summary[v][b][m][k] for k in ('fpr','recall')}
                                   for m in MASKS}
    d=ROOT/'control/masks'
    d.mkdir(exist_ok=True)
    files={}
    for file,obj in [('cells',cells),('summary',summary),('deltas',deltas)]:
        path=d/(file+'.json')
        pin(path,obj)
        files[file]=sha(path)
    receipt=dict(verified=True,commit=version['commit'],mask_code=commit,release=sha(f),files=files,
                 views={v:len(ids) for v,ids in selections.items()},empty_flips=0,empty_max_abs=max(errors),
                 n_endpoints=len(cells),n_scores_per_mask=totals)
    pin(d/'receipt.json',receipt)
    print(receipt)


if __name__=='__main__':
    main()
