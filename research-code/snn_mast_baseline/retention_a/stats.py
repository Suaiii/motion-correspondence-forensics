"""CPU estimates on intact real/H/W triplets. No post-treatment threshold selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from time import perf_counter
import numpy as np
from contract import (ARMS,CELLS,CFG,COND,DIRS,FIELDS,RUN,SEEDS,STEPS,check,label,layout,load_cell,
                      read,report,same,sealed,sha,sources,space,table,validate_snapshot)

MODES = ('fixed5','recal5','fixed1','recal1','equal5')
PAIRS = ((2,1),(0,1),(0,2))
KINDS = ('real','seen','held')


def weights(n,rng):
    draws = CFG['bootstrap']['draws']
    return np.vstack((np.ones(n,dtype=np.int32),rng.multinomial(n,np.full(n,1/n),size=draws).astype(np.int32)))


def ranked(values,w,rank):
    order = np.argsort(-values,kind='stable')
    i = np.argmax(w[:,order].cumsum(1,dtype=np.int32)>=rank,axis=1)
    return values[order[i]]


def exceed(values,w,cut):
    if np.ndim(cut)==0:
        return (w@(values>cut).astype(np.int32))/len(values)
    order = np.argsort(values,kind='stable')
    chosen = np.searchsorted(values[order],cut,side='right')
    cdf = np.c_[np.zeros(len(w),np.int32),w[:,order].cumsum(1,dtype=np.int32)]
    return (len(values)-cdf[np.arange(len(w)),chosen])/len(values)


def equal_fpr(scores,w):
    n = w.shape[1]
    target = CFG['equal_diagnostic']*n
    real = scores[0]
    order = np.argsort(-real,kind='stable')
    v,starts = np.unique(-real[order],return_index=True)
    mass = np.add.reduceat(w[:,order],starts,axis=1,dtype=np.int32)
    total = mass.cumsum(1,dtype=np.int32)
    at = (np.arange(len(w)),np.argmax(total>=target,axis=1))
    frac = 1-(total[at]-target)/mass[at]
    cut = -v[at[1]]
    result = np.array([exceed(x,w,cut)+frac*np.einsum('ij,ij->i',w,x==cut[:,None])/n for x in scores])
    check(np.allclose(result[0],.05,rtol=0,atol=1e-12),'equal FPR boundary')
    return result


def endpoint(scores,cal,w,cw):
    out = []
    for rank in CFG['strict_greater_ranks']:
        for cut in (np.sort(cal)[-rank],ranked(cal,cw,rank)):
            out.append([[exceed(x,w,cut) for x in a] for a in scores])
    out.append([equal_fpr(a,w) for a in scores])
    return np.array(out)


def errors(a,b):
    """A->B; use *all* real and held clips even where neither prediction moved."""
    up = (~a & b).sum(1)
    down = (a & ~b).sum(1)
    n = a.shape[1]
    net = up[2]-down[2]-up[0]+down[0]
    check(np.array_equal(up-down,b.sum(1)-a.sum(1)),'exchange counts')
    return dict(real_n=n,fp_added=up[0],fp_corrected=down[0],seen_n=n,seen_found=up[1],seen_lost=down[1],
                held_n=n,held_found=up[2],held_lost=down[2],net=net,denominator=2*n,gain_pp=50*net/n)


def points(key,scores,cal,values,rows,swaps):
    n = scores.shape[-1]
    for mode,cut in zip(('fixed5','fixed1','equal5'),(*np.sort(cal)[[-21,-5]],None),strict=True):
        y = scores>cut if cut is not None else None
        v = values[MODES.index(mode),:,:,0]
        e = (1+v[:,0]-v[:,2])/2
        for i,k in enumerate(COND):
            counts = y[i].sum(1).tolist() if cut is not None else ['']*3
            rows.append(dict(**key,mode=mode,condition=k,threshold=cut if cut is not None else '',n_per_role=n,
               fp=counts[0],seen_hit=counts[1],held_hit=counts[2],fpr_pct=100*v[i,0],seen_pct=100*v[i,1],
               held_pct=100*v[i,2],E_pct=100*e[i]))
        if cut is not None:
            for i,j in PAIRS:
                row = errors(y[i],y[j])
                check(abs(row['gain_pp']-100*(e[i]-e[j]))<1e-10,'net vs E')
                swaps.append(dict(**key,mode=mode,before=COND[i],after=COND[j],**row))


def diagnostics(key,diag,ix,channels,rows):
    for role,idx in zip(KINDS,ix,strict=True):
        for k,cond in enumerate(('P','C')):
            for i in range(7):
                block = diag[idx,k,i]
                totals = dict(zip(FIELDS,block.sum(0),strict=True))
                n = len(idx)*STEPS
                changed = totals['changed']
                check(totals['up']+totals['down']==changed and 0<=totals['l1']<=changed<=n and
                      abs(totals['sum_donor']-totals['sum_u']-totals['signed'])<1e-7,'dose consistency')
                clips = int((block[:,1]>0).sum())
                rows.append(dict(**key,role=role,condition=cond,group=i,channel=int(channels[k,i]%20),clips=len(idx),
                                 changed_clips=clips,positions=n,**totals,changed_fraction=changed/n,
                                 mean_abs=totals['l1']/n,mean_abs_changed=totals['l1']/changed if changed else ''))


def matching_summary(matches,doses):
    a,b = CFG['matching']['ratio_bounds']
    result = []
    for arm in ARMS:
        for d in DIRS:
            pairs = [x for x in matches if x['arm']==arm and x['train']==d]
            flags = sum(x['activity_flag'] for x in pairs)
            check(len(pairs)==21,'channel pairs')
            for role in KINDS:
                r = dict(arm=arm,train=d,role=role,pairs=len(pairs),activity_flags=flags,
                         median_abs_smd=np.median([x['abs_smd'] for x in pairs]),
                         median_abs_p_d=np.median([abs(x['p_d']) for x in pairs]),
                         median_abs_c_d=np.median([abs(x['c_d']) for x in pairs]))
                for cond in ('P','C'):
                    subset = [x for x in doses if x['arm']==arm and x['train']==d and x['condition']==cond and
                              x['role']==role and x['panel']==989]
                    check(len(subset)==21,'dose pairs')
                    size = sum(x['positions'] for x in subset)
                    r[cond+'_positions'] = size
                    r[cond+'_clip_channel_coverage'] = sum(x['changed_clips'] for x in subset)/sum(x['clips'] for x in subset)
                    for m in ('l1','changed','u_zero','donor_zero','u_sat','donor_sat'):
                        r[cond+'_'+m] = sum(x[m] for x in subset)/size
                ratio = r['P_l1']/r['C_l1'] if r['C_l1'] else None
                r['P_to_C_l1'] = ratio
                r['dose_flag'] = int(ratio is None or not a<=ratio<=b)
                r['limit_attribution'] = int(role!='seen' and (flags/len(pairs)>=CFG['matching']['flagged_pair_fraction'] or r['dose_flag']))
                result.append(r)
    return result


def interval(x,sw):
    # x: three whole seeds by (unweighted point + paired ancestor/calibration draws).
    estimate = x[:,0].mean()
    draws = np.einsum('sd,ds->d',x[:,1:],sw[1:])/3
    lo,hi = np.quantile(draws,CFG['bootstrap']['interval'])
    result = dict(point=estimate,lo=lo,hi=hi)
    for i,s in enumerate(SEEDS):
        for prefix,part in [('seed',x[i]),('omit',np.delete(x,i,axis=0).mean(0))]:
            key = f'{prefix}{s}'
            result[key] = part[0]
            result[key+'_lo'],result[key+'_hi'] = np.quantile(part[1:],CFG['bootstrap']['interval'])
    return result


def aggregate(n,cube,sw,summary):
    # [seed, direction, arm, workpoint, condition, role, draw].
    for k,mode in enumerate(MODES):
        for di,d in enumerate((*DIRS,'macro')):
            raw = cube[:,di,:,k] if di<2 else cube[:,:,:,k].mean(1)
            for ai,arm in enumerate((*ARMS,'i1d1-i1d0')):
                scores = raw[:,ai] if ai<2 else raw[:,0]-raw[:,1]
                fpr,seen,held = [100*scores[:,:,j] for j in range(3)]
                e = ((100 if ai<2 else 0)+fpr-held)/2
                def record(pair,metric,vals):
                    summary.append(dict(panel=n,mode=mode,train=d,arm=arm,measure=pair,metric=metric,**interval(vals,sw)))
                if ai<2:
                    for i,c in enumerate(COND):
                        for name,mat in [('fpr_pct',fpr),('seen_pct',seen),('held_pct',held),('E_pct',e)]:
                            record(c,name,mat[:,i])
                for i,j in PAIRS:
                    pair = COND[i]+'to'+COND[j]
                    for name,mat in [('fpr_delta_pp',fpr),('seen_delta_pp',seen),('held_delta_pp',held)]:
                        record(pair,name,mat[:,j]-mat[:,i])
                    record(pair,'gain_pp',e[:,i]-e[:,j])


def decision(rows):
    idx = {(r['train'],r['measure'],r['metric'],r['arm']):r for r in rows if r['panel']==989 and r['mode']=='fixed5'}
    g = CFG['gate']
    flags = {}
    for p in ('CtoP','UtoP'):
        macro = idx['macro',p,'gain_pp','i1d1']
        flags[p+'_directions'] = all(idx[d,p,'gain_pp','i1d1']['point']>g['min_each_strict_pp']+1e-12 for d in DIRS)
        flags[p+'_macro'] = macro['point']>=g['macro_min_pp']
        flags[p+'_lower'] = macro['lo']>g['min_lower_strict_pp']+1e-12
        flags[p+'_omit'] = min(macro[f'omit{s}'] for s in SEEDS)>=g['min_omit_pp']-1e-12
    flags['fpr'] = max(idx[d,'UtoP','fpr_delta_pp','i1d1']['point'] for d in DIRS)<=g['max_each_fpr_pp']
    extra = idx['macro','CtoP','gain_pp','i1d1-i1d0']
    return dict(criteria=flags,screen_pass=all(flags.values()),positive_interaction_lower=extra['lo']>1e-12)


def main():
    start = perf_counter()
    validate_snapshot()
    space()
    gate = read(RUN/'admitted12.json')
    check(gate['commit']==RUN.name and len(gate['models'])==12,'matrix')
    views,parts = sources()
    matches,rows,swaps,doses,summary = [],[],[],[],[]
    rng = np.random.default_rng(CFG['bootstrap']['seed'])
    for n in CFG['dev']:
        grid = layout(n,views,parts)
        w,cw,sw = [weights(size,rng) for size in (n,400,3)]
        results = []
        for cell in CELLS:
            s,d,arm = cell
            tag = label(cell)
            path = RUN/'models'/tag
            meta = sealed(path/'complete.json',gate['models'][tag])
            selected = sealed(path/'selection.json',meta['selection_sha256'])
            key = dict(seed=s,train=d,arm=arm)
            if n==989:
                matches.extend(dict(**key,**r) for r in selected['pairs'])
            ix = grid if d=='H' else grid[[0,2,1]]
            with load_cell(cell) as z:
                same(z['dev'],parts['development_test'],'dev order')
                same(z['cal_ids'],parts['calibration'],'cal order')
                check(z['channels'].tolist()==selected['channels'],'published masks')
                scores,cal = z['scores'].T[:,ix],z['calibration']
                values = endpoint(scores,cal,w,cw)
                results.append(values)
                points(dict(panel=n,**key),scores,cal,values,rows,swaps)
                diagnostics(dict(panel=n,**key),z['dose'],ix,z['channels'],doses)
        cube = np.array(results).reshape(3,2,2,len(MODES),3,3,len(w))
        aggregate(n,cube,sw,summary)
        print('paired intervals',n,round(perf_counter()-start,2),flush=True)
    balance = matching_summary(matches,doses)
    flags = decision(summary)
    flags['attribution_limited'] = {arm:any(x['limit_attribution'] for x in balance if x['arm']==arm) for arm in ARMS}
    tables = {key:table(key,lines) for key,lines in [('endpoints',rows),('exchanges',swaps),('matches',matches),
              ('dose',doses),('balance',balance),('intervals',summary)]}
    report(RUN/'stats.json',dict(status='pass',commit=RUN.name,gate=flags,tables=tables,
           numpy=np.__version__,admitted_sha256=sha(RUN/'admitted12.json'),seconds=perf_counter()-start))


if __name__=='__main__':
    main()
