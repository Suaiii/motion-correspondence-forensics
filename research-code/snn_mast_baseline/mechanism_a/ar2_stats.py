"""Paired A-R2 working points, transfer interactions, and source-specific error transitions."""
from time import perf_counter

import numpy as np

from ar2_data import ARMS, RUN, SOURCES, VIEWS, admitted, cells, context
from ar2_replay import sealed
from core import ROLES, read, report, require, sha


def weights(n, draws, rng):
    return np.vstack((np.ones(n,dtype=np.int64),rng.multinomial(n,np.full(n,1/n),size=draws)))


def exceed(scores, cuts, w):
    order = np.argsort(scores, kind='stable')
    cdf = np.c_[np.zeros(len(w),dtype=np.int64),w[:,order].cumsum(axis=1)]
    below = np.searchsorted(scores[order],cuts,side='right')
    return 1-cdf[np.arange(len(w)),below]/w.shape[1]


def resampled(cal, w, rank):
    order = np.argsort(cal,kind='stable')
    q = np.argmax(w[:,order].cumsum(axis=1) >= len(cal)-rank+1,axis=1)
    return cal[order[q]]


def equal_fpr(scores, w):
    """Interpolate through a tied threshold using the real scores for this view."""
    real = scores[0]
    order = np.argsort(-real,kind='stable')
    knots, starts = np.unique(-real[order],return_index=True)
    mass = np.add.reduceat(w[:,order], starts,axis=1)
    cumul = mass.cumsum(axis=1)
    target = .05*w.shape[1]
    at = np.argmax(cumul>=target,axis=1)
    chosen = np.arange(len(w)),at
    fraction = 1-(cumul[chosen]-target)/mass[chosen]
    cut = -knots[at]
    return np.array([exceed(v,cut,w) + fraction*((w*(v==cut[:,None])).sum(axis=1)/w.shape[1])
                     for v in scores])


def transition(clean, changed, cut, w, positive):
    a = (clean > cut[:,None]) == positive
    b = (changed > cut[:,None]) == positive
    bits = (a & ~b, ~a & b, ~a & ~b, a & b)
    counts = {k:np.einsum('bi,bi->b', m,w) for k,m in zip(
        ('new_error','corrected','persistent_error','persistent_correct'),bits)}
    require(np.all(sum(counts.values()) == w.shape[1]), 'Transition denominators')
    eligible = counts['new_error']+counts['persistent_correct']
    ratio = np.divide(counts['new_error'],eligible,out=np.full(len(w),np.nan),where=eligible>0)
    return dict(**{k:v/w.shape[1] for k,v in counts.items()},
                clean_hits=eligible/w.shape[1],loss_given_clean_hit=ratio)


def summarize(rows, seed_weights):
    points = rows[:,0]
    finite = np.isfinite(rows)
    used = (finite[:,1:].T*seed_weights).sum(axis=1)
    draws = np.divide(np.nansum(rows[:,1:].T*seed_weights,axis=1),used,
                      out=np.full(len(used),np.nan),where=used>0)
    valid = draws[np.isfinite(draws)]
    keep = points[np.isfinite(points)]
    loo = [float(np.nanmean(r)) if np.isfinite(r).any() else None
           for r in (np.delete(points,i) for i in range(len(points)))]
    return dict(point=float(keep.mean()) if len(keep) else None,
                ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
                by_seed=[float(v) if np.isfinite(v) else None for v in points],
                leave_one_out=loo, undefined_draws=int(len(draws)-len(valid)))


def endpoint_metrics(score,cal,w,cw):
    from audit_primary import auc_rank

    out = {}
    for v,name in enumerate(VIEWS):
        ap = np.arange(w.shape[1])
        for j,role in enumerate(ROLES[1:],1):
            out[f'auroc/{name}/{role}'] = auc_rank(score[v,0],score[v,j],ap,ap,w)
        matched = equal_fpr(score[v],w)
        require(np.allclose(matched[0],.05,rtol=0,atol=1e-12), 'Equal FPR reconstruction')
        for j,role in enumerate(ROLES):
            out[f'equal5/{name}/{role}'] = matched[j]
        for alpha,rank in (('0.05',21),('0.01',5)):
            for mode,cut in ((f'fixed{alpha}',np.repeat(np.sort(cal)[-rank],len(w))),
                             (f'recal{alpha}',resampled(cal,cw,rank))):
                for j,role in enumerate(ROLES):
                    out[f'{mode}/{name}/{role}'] = exceed(score[v,j],cut,w)
                    if v:
                        trans = transition(score[0,j],score[v,j],cut,w,j!=0)
                        before = exceed(score[0,j],cut,w)
                        after = out[f'{mode}/{name}/{role}']
                        require(np.allclose((before-after)*(1 if j else -1),trans['new_error']-trans['corrected'],
                                            rtol=0,atol=1e-12), 'Transitions disagree with recall/FPR')
                        out.update({f'{mode}/{name}/{role}/{k}':val for k,val in trans.items()})
    return out


def interaction(models):
    out = {}
    for arm in ARMS:
        for mode in ('fixed0.05','recal0.05','equal5','fixed0.01','recal0.01','auroc'):
            for treatment in VIEWS[1:]:
                ts = []
                for t,other,role in (('H','W',ROLES[1]),('W','H',ROLES[2])):
                    seen,held = models[t,arm],models[other,arm]
                    clean, changed = f'{mode}/original/{role}', f'{mode}/{treatment}/{role}'
                    ls = seen[clean]-seen[changed]
                    lh = held[clean]-held[changed]
                    gap_clean, gap_changed = seen[clean]-held[clean],seen[changed]-held[changed]
                    j = lh-ls
                    require(np.allclose(j,gap_changed-gap_clean,rtol=0,atol=1e-12), 'Transfer interaction identity')
                    row = dict(J=j,L_held=lh,L_seen=ls,clean_gap=gap_clean,encoded_gap=gap_changed,
                               held_encoded=held[changed],seen_encoded=seen[changed])
                    ts.append(row)
                    out.update({f'{mode}/{treatment}/{arm}/{t}/{k}':v for k,v in row.items()})
                out.update({f'{mode}/{treatment}/{arm}/macro/{k}':(ts[0][k]+ts[1][k])/2 for k in ts[0]})
                if mode != 'auroc':
                    for source in SOURCES:
                        fpr = models[source,arm]
                        out[f'{mode}/{treatment}/{arm}/{source}/FPR_increase'] = (
                            fpr[f'{mode}/{treatment}/real']-fpr[f'{mode}/original/real'])
    for key in list(out):
        if '/i1d1/' in key:
            out[key.replace('/i1d1/','/snn_minus_continuous/')] = out[key]-out[key.replace('/i1d1/','/i1d0/')]
    return out


def primary_gate(contract, panels):
    main = panels['989']['interactions']
    def pair(scope, condition, arm, target='macro'):
        return [scope[f'{condition}/{arm}/{target}/{k}'] for k in ('J','L_held')]
    condition = 'fixed0.05/crf32'
    snn = pair(main,condition,'i1d1')
    gates = contract['AR2']['joint_minima']
    checks = {k:v['point']>=gates[k] and v['ci95'][0]>0
              for k,v in zip(('J','held_recall_loss'),snn)}
    checks['both_targets_positive'] = all(v['point']>0 for t in SOURCES for v in pair(main,condition,'i1d1',t))
    checks['no_sensitivity_reversal'] = all(v['point']>=0
        for scope, mode in ((panels['993']['interactions'],'fixed0.05'),(main,'recal0.05'),(main,'equal5'))
        for v in pair(scope,f'{mode}/crf32','i1d1'))
    excess = pair(main,condition,'snn_minus_continuous')
    priority = all(checks.values())
    discrete = priority and all(v['ci95'][0]>0 and min(v['leave_one_out'])>0 for v in excess)
    discrete &= all(v['point']>0 for t in SOURCES for v in pair(main,condition,'snn_minus_continuous',t))
    fpr = {f'{arm}/{src}':x['point']>=contract['AR2']['fpr_warning_increase'] and x['ci95'][0]>0
           for arm in ARMS for src in SOURCES for x in [main[f'{condition}/{arm}/{src}/FPR_increase']]}
    return dict(priority_to_localize=priority, discrete_priority=discrete, support=checks, fpr_warnings=fpr)


def run():
    start = perf_counter()
    config, contract, key = context()
    manifest = admitted(key)
    require(set(read(RUN/'pilot.json')['checked']) == {f'101-{s}-{a}-D' for s in SOURCES for a in ARMS},
            'First four engineering replays not admitted')
    seeds = contract['seeds']
    sources = {cell:sealed(cell,key,manifest) for cell in cells(contract)}
    rng = np.random.default_rng(contract['AR2']['bootstrap_seed'])
    sizes = {}
    for size in ('989','993'):
        layout = np.array(manifest['layout'][size],dtype=np.int64)
        n = int(size)
        require(layout.shape == (3,n) and len(set(layout.ravel())) == 3*n, 'Panel shape')
        draws = contract['bootstrap_draws']
        w,cw,sw = (weights(k,draws,rng) for k in (n,400,len(seeds)))
        view_rows, interaction_rows = [], []
        for seed in seeds:
            model = {}
            for src in SOURCES:
                for arm in ARMS:
                    scores,cal,_ = sources[seed,src,arm]
                    facts = endpoint_metrics(scores[:,layout],cal,w,cw)
                    model[src,arm] = facts
            view_rows.append({f'{src}/{arm}/{k}':v for (src,arm),table in model.items() for k,v in table.items()})
            interaction_rows.append(interaction(model))
        def panel_summary(items):
            return {k:summarize(np.array([x[k] for x in items]),sw[1:]) for k in items[0]}
        sizes[size] = dict(ancestors=n, absolute=panel_summary(view_rows),interactions=panel_summary(interaction_rows))
    for t, expected in config['clean_snn_transfer_losses'].items():
        actual = sizes['989']['interactions'][f'fixed0.05/crf32/i1d1/{t}/clean_gap']['point']
        require(np.isclose(expected,actual,atol=1e-12,rtol=0),f'B4 baseline transfer {t} changed')
    for t, expected in config['clean_snn_recall'].items():
        other = SOURCES[1-SOURCES.index(t)]
        role = ROLES[1+SOURCES.index(t)]
        for mode,src in (('seen',t),('held',other)):
            entry = sizes['989']['absolute'][f'{src}/i1d1/fixed0.05/original/{role}']
            require(np.isclose(expected[mode],entry['point'],atol=1e-12,rtol=0),
                    f'B4 original recall changed: {t}, {mode}')
    report(RUN/'results.json',dict(**key, panels=sizes,seeds=seeds,draws=contract['bootstrap_draws'],
            decision=primary_gate(contract,sizes),inputs_sha256=sha(RUN/'inputs.json'),cpu_seconds=perf_counter()-start))


if __name__ == '__main__':
    run()
