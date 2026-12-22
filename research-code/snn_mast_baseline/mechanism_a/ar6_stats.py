"""A-R6 paired estimates from archived or frozen scores. Always CPU, no model import."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from itertools import product
import sys
from time import perf_counter
import numpy as np
from ar6_core import (A, ARMS, C, CELLS, CFG, CONDITIONS, DIRECTIONS, KINDS, PAIRS, RUN, SEEDS,
                      TARGETS, TIERS, archive, check, check_run, cuts, free, indices, label, panel,
                      read, report, sha, table, tier, view_index)


def counts(rng, n):
    z = rng.multinomial(n,np.full(n,1/n),size=C['bootstrap']['draws'])
    return np.vstack([np.ones(n,dtype=np.int32),z.astype(np.int32)])


def grouped(scores, w):
    order = np.argsort(-scores,kind='stable')
    unique, starts = np.unique(-scores[order],return_index=True)
    mass = np.add.reduceat(w[:,order],starts,axis=1,dtype=np.int32)
    return -unique, mass, mass.cumsum(1,dtype=np.int32)


def cut_draws(cal, cw):
    score, _, ranks = grouped(cal,cw)
    return [score[np.argmax(ranks >= rank,axis=1)] for _,rank in TARGETS]


def credited(w, flags):
    return np.einsum('ij,j->i',w,flags.astype(np.int32),dtype=np.int64) / w.shape[1]


def auc(real, fake, w):
    # Accumulate positive vs negative tie blocks in ascending pooled score order.
    n = len(real)
    values = np.r_[real,fake]
    order = values.argsort(kind='stable')
    starts = np.r_[0,np.flatnonzero(np.diff(values[order]))+1]
    out = []
    for i in range(0,len(w),128):
        weight = w[i:i+128,order % n]
        pos = np.add.reduceat(weight * (order>=n),starts,axis=1,dtype=np.int32)
        neg = np.add.reduceat(weight * (order<n),starts,axis=1,dtype=np.int32)
        out.append(((2*neg.cumsum(1,dtype=np.int32)-neg)*pos).sum(1)/(2*n*n))
    return np.concatenate(out)


def operating(scores, w, threshold_draws):
    n = w.shape[1]
    values = {}
    for (alpha,_), threshold in zip(TARGETS,threshold_draws,strict=True):
        for role, x in zip(KINDS,scores,strict=True):
            values[f'{alpha}|fixed|{role}'] = credited(w,x>threshold[0])
            values[f'{alpha}|recalibrated|{role}'] = (w * (x > threshold[:,None])).sum(1)/n
    unique, mass, ranks = grouped(scores[0], w)
    index = np.argmax(ranks >= n*.05,axis=1)
    row = np.arange(len(w))
    fraction = 1-(ranks[row,index] - n*.05)/mass[row,index]
    cut = unique[index,None]
    check(((fraction>=0)&(fraction<=1)).all(), 'tie interpolation')
    for role, x in zip(KINDS,scores,strict=True):
        matched = ((w*(x>cut)).sum(1) + (w*(x==cut)).sum(1)*fraction)/n
        if role == 'fpr':
            check(np.max(np.abs(matched-.05)) <= 1e-12, 'matched FPR')
        else:
            values['equal5|'+role] = matched
            values['auroc|'+role] = auc(scores[0],x,w)
    values['auroc|macro'] = .5*(values['auroc|seen'] + values['auroc|held'])
    return values


def summarize(matrix, seed_weights):
    check(matrix.shape == seed_weights.shape, 'paired seed axis')
    per_seed = matrix[0]
    draws = (matrix[1:]*seed_weights[1:]).mean(1)
    lo, hi = np.quantile(draws,[.025,.975])
    return dict(point=per_seed.mean(), lo=lo, hi=hi,
                **{f's{seed}':v for seed,v in zip(SEEDS,per_seed,strict=True)},
                **{f'omit{seed}':np.delete(per_seed,i).mean() for i,seed in enumerate(SEEDS)})


def aggregate(n, name, cells, seed_weights, output, contrast):
    # cells[seed,direction,arm][metric] holds the point and all paired draws.
    for d, arm in product((*DIRECTIONS,'macro'),(*ARMS,'excess') if contrast else ARMS):
        for key in cells[CELLS[0]]:
            def series(s,a):
                if d != 'macro':
                    return cells[s,d,a][key]
                return (cells[s,'H',a][key]+cells[s,'W',a][key])*.5
            matrix = np.column_stack([series(s,arm) if arm != 'excess' else
                                      series(s,ARMS[0])-series(s,ARMS[1]) for s in SEEDS])
            output.append(dict(panel=n,contrast=name,source=d,arm=arm,metric=key,**summarize(matrix,seed_weights)))


def transfers(base, left, right, left_cuts, right_cuts, strata, support, w, rows, flags):
    """Every comparison is left minus right. Gains = 0->1 when moving right to left."""
    values = {}
    for (alpha,_), ca, cb in zip(TARGETS,left_cuts,right_cuts,strict=True):
        for role, x, y, bins, repeats in zip(KINDS,left,right,strata,support,strict=True):
            a, b = x>ca, y>cb
            plus, minus = a & ~b, b & ~a
            check(plus.sum()-minus.sum() == a.sum()-b.sum(), 'net decisions')
            for col, mask in [('gain',plus), ('loss',minus)]:
                values[f'{alpha}|{role}|{col}'] = credited(w,mask)
            flags.setdefault((base['contrast'],base['source'],base['arm'],alpha,role),[]).append((plus,minus))
            dx = x.astype(float)-y
            dm = dx - (ca-cb)
            for k, group in enumerate((*TIERS,'all')):
                take = (bins==k) if k < 3 else np.ones(len(x),bool)
                num = take.sum()
                metric = dict(n=num, changed=(take & (dx!=0)).sum(), right=(b&take).sum(), left=(a&take).sum(),
                              gain=(plus&take).sum(), loss=(minus&take).sum(), repeat_p=repeats[take].sum(),
                              repeated_clips=(repeats[take]>0).sum(),
                              logit=dx[take].mean() if num else None, abs_logit=np.abs(dx[take]).mean() if num else None,
                              margin=dm[take].mean() if num else None, abs_margin=np.abs(dm[take]).mean() if num else None)
                check(metric['left']-metric['right'] == metric['gain']-metric['loss'],'stratum arithmetic')
                rows.append(dict(**base,alpha=alpha,role=role,tier=group,**metric))
    return values


def unique(n, flags, output):
    for name, arm, alpha, role in sorted({(k[0],k[2],k[3],k[4]) for k in flags}):
        for d in (*DIRECTIONS,'both'):
            dirs = DIRECTIONS if d == 'both' else (d,)
            ns = np.asarray([r for source in dirs for r in flags[name,source,arm,alpha,role]]).sum(axis=0)
            gain, loss = ns
            output.append(dict(panel=n,contrast=name,source=d,arm=arm,alpha=alpha,role=role,
                               events=n*len(SEEDS)*len(dirs),gain=gain.sum(),loss=loss.sum(),
                               unique_gain=(gain>0).sum(),unique_loss=(loss>0).sum(),
                               both_signs=((gain>0)&(loss>0)).sum(),unique_changed=((gain+loss)>0).sum(),
                               **{f'{k}_{j}':(v==j).sum() for k,v in [('g',gain),('l',loss)] for j in range(7)}))


def gate(totals, equal):
    # Use integer net counts, keeping signs exact even at a zero-difference boundary.
    rules = A['primary_screen_pp']
    held = totals[989,'held']
    checks = dict(held_macro=100*held.sum() >= rules['held_macro_min']*989*6,
                  held_directions=held.sum(0).min() > 0,
                  positive_seeds=(held.sum(1)>0).sum() >= rules['positive_seed_macros_min'],
                  fpr_directions=100*totals[989,'fpr'].sum(0).max() <= rules['each_direction_fpr_max']*989*3,
                  seen_macro=100*totals[989,'seen'].sum() >= rules['seen_macro_min']*989*6,
                  equal_fpr=equal>0,panel993=totals[993,'held'].sum()>0)
    return dict(checks=checks, passed=all(checks.values()))


def load_frozen(cell, splits, admission):
    path = RUN / 'models' / label(cell)
    sha(path/'complete.json',admission['receipts'][label(cell)])
    receipt = read(path/'complete.json')
    check(receipt['commit']==RUN.name and receipt['conditions']==list(CONDITIONS) and receipt['unchanged'], 'model seal')
    grouped = {}
    for part, split in [('cal','calibration'),('dev','development_test')]:
        arrays, ids = [], []
        for file in receipt['files']:
            if file['split'] != part:
                continue
            f = path/file['name']
            sha(f,file['sha256'])
            with np.load(f,allow_pickle=False) as data:
                arrays.append(data['logits'])
                ids.append(data['rows'])
        indices(np.concatenate(ids),splits[split],part)
        grouped[part] = np.concatenate(arrays)
        check(grouped[part].shape == (len(splits[split]),8) and np.isfinite(grouped[part]).all(),part)
    return {name:(grouped['cal'][:,i],grouped['dev'][:,i]) for i,name in enumerate(CONDITIONS)}


def main(stage):
    start = perf_counter()
    check_run()
    check(stage in ('cross','frozen'), 'stage')
    cross = stage == 'cross'
    inputs = read(RUN/'inputs.json')
    check(inputs['commit']==RUN.name and inputs['status']=='pass', 'input audit')
    views,splits = view_index()
    if cross:
        methods = ('D','aligned')
        pairs = (('aligned','D'),)
        raw = {cell:{m:archive(cell,m,splits) for m in methods} for cell in CELLS}
    else:
        methods, pairs = CONDITIONS, PAIRS
        finished = read(RUN/'admission12.json')
        check(finished['status']=='pass' and len(finished['receipts'])==12, 'all 12 required')
        raw = {cell:load_frozen(cell,splits,finished) for cell in CELLS}
    support_path = RUN/'evaluation-support.npz'
    sha(support_path,inputs['support']['evaluation'])
    with np.load(support_path,allow_pickle=False) as z:
        indices(z['rows'],np.r_[splits['calibration'],splits['development_test']],'coverage rows')
        bins, repeat = tier(z['moved'][400:]),z['repeated_p'][400:]
    rng = np.random.default_rng(C['bootstrap']['seed'])
    tables = dict(endpoints=[],levels=[],contrasts=[],exchanges=[],ancestors=[])
    totals = {}
    for n in C['panels_in_order']:
        lookup = panel(n,views)
        sel = np.searchsorted(splits['development_test'],lookup)
        check(np.array_equal(splits['development_test'][sel],lookup),'dev row join')
        w,cw,sw = [counts(rng,size) for size in (n,400,3)]
        levels = {m:{} for m in methods}
        differences = {pair:{} for pair in pairs}
        flags = {}
        for key in KINDS:
            totals[n,key] = np.zeros((3,2),dtype=int)
        for cell in CELLS:
            s,d,a = cell
            use = sel if d=='H' else sel[[0,2,1]]
            xt = {m:raw[cell][m][1][use] for m in methods}
            thresholds = {m:cut_draws(raw[cell][m][0],cw) for m in (methods if cross else ('T0',))}
            cutoff = {}
            for m in methods:
                anchor = m if cross else 'T0'
                threshold = thresholds[anchor]
                cutoff[m] = cuts(raw[cell][anchor][0])
                check(cutoff[m]==[float(t[0]) for t in threshold],'reference thresholds')
                values = operating(xt[m],w,threshold)
                levels[m][cell] = values
                tables['endpoints'].append(dict(panel=n,seed=s,source=d,arm=a,method=m,anchor=anchor,
                    cut5=cutoff[m][0],cut1=cutoff[m][1],**{k:v[0] for k,v in values.items() if 'recalibrated' not in k}))
            for left,right in pairs:
                name = left+'-'+right
                base = dict(panel=n,seed=s,source=d,arm=a,contrast=name)
                changes = transfers(base,xt[left],xt[right],cutoff[left],cutoff[right],bins[use],repeat[use],
                                    w,tables['exchanges'],flags)
                values = {k:v-levels[right][cell][k] for k,v in levels[left][cell].items()}
                for alpha,_ in TARGETS:
                    for j,role in enumerate(KINDS):
                        net = changes[f'{alpha}|{role}|gain']-changes[f'{alpha}|{role}|loss']
                        check(np.max(np.abs(net-values[f'{alpha}|fixed|{role}'])) < 1e-12,'paired exchange')
                        if alpha=='0.05' and a=='i1d1' and (left,right)==pairs[0]:
                            totals[n,role][SEEDS.index(s),DIRECTIONS.index(d)] = (
                                (xt[left][j]>cutoff[left][0]).sum()-(xt[right][j]>cutoff[right][0]).sum())
                differences[left,right][cell] = {**values,**changes}
        for name, values in levels.items():
            aggregate(n,name,values,sw,tables['levels'],False)
        for pair, values in differences.items():
            aggregate(n,'-'.join(pair),values,sw,tables['contrasts'],True)
        unique(n,flags,tables['ancestors'])
        print(stage,n,'paired estimates complete',flush=True)
    main_name = '-'.join(pairs[0])
    def effect(name,d,metric):
        row, = [r for r in tables['contrasts'] if (r['panel'],r['contrast'],r['source'],r['arm'],r['metric']) ==
                (989,name,d,'i1d1',metric)]
        return row['point']
    equal = effect(main_name,'macro','equal5|held')
    decision = gate(totals,equal)
    if cross:
        for key, target in CFG['ar5_net_989_snn'].items():
            d, role = key.split('_')
            check(totals[989,role][:,DIRECTIONS.index(d)].sum() == target,'0A '+key)
        check(not decision['passed'],'historical screen changed')
    else:
        decision['spatial_both'] = all(effect(name,d,'equal5|held') > 0 for name in
                                       ('aligned-T0','aligned-sham') for d in DIRECTIONS)
    exports = {stage+'_'+k:table(RUN/'export'/f'{stage}_{k}.csv',v) for k,v in tables.items()}
    summary = dict(commit=RUN.name,stage=stage,primary=main_name,exports=exports,screen=decision,
                   nets={f'{n}|{k}':v.tolist() for (n,k),v in totals.items()},seconds=perf_counter()-start,
                   bootstrap=C['bootstrap'],free_bytes=free(),status='pass')
    report(RUN/f'{stage}.json',summary)
    print(stage,summary['nets']['989|held'],summary['nets']['989|fpr'],decision,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
