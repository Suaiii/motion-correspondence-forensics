"""Paired finite-panel analysis and frozen decision gates for B6."""

from pathlib import Path
import os
import sys
from time import perf_counter

from analyze import auc_draws, counts, resampled_cutoff
from b3_data import report
from b3_evaluate import matched
from b6_data import ARMS, HEADS, TARGETS, cells, context, load_inputs, name, panel_positions
from b6_probe import artifact
from readout import read_json, require, sha
import numpy as np


def read_scores(root,cfg,key,source):
    digest = sha(root/'inputs.json')
    output = {}
    for cell in cells(cfg):
        target = root/'models'/name(cell)
        receipt = artifact(target,'scores',key,digest)
        with np.load(target/'scores.npz',allow_pickle=False) as data:
            require(all(np.array_equal(data[f'{t}_indices'],source[t]) for t in ('dev','cal')), 'Analysis axis')
            values = {h:(data[f'{h}_cal'],data[f'{h}_dev']) for h in HEADS}
        for h,(cal,dev) in values.items():
            require(cal.shape==(400,) and dev.shape==(2979,) and np.isfinite(cal).all()
                    and np.isfinite(dev).all() and all(
                    float(np.sort(cal)[-rank])==receipt['cutoffs'][h][alpha]
                    for alpha,rank in cfg['strict_greater_ranks'].items()), 'Frozen head threshold')
        output[cell] = values
    return output


def mean_draws(raw, seed):
    return np.einsum('ds,sd->d',seed,raw)/seed.sum(axis=1)


def summarize(raw,seed):
    point_by_seed = raw[:,0]
    interval = np.quantile(mean_draws(raw,seed)[1:],[.025,.975])
    leave_one = (point_by_seed.sum()-point_by_seed)/(len(point_by_seed)-1)
    return dict(point=float(np.mean(point_by_seed)),ci95=interval.tolist(),
                per_seed=point_by_seed.tolist(),leave_one_seed_out=leave_one.tolist())


def decision_rate(score,cut,weights):
    return np.einsum('dn,dn->d',weights,score>cut[:,None],dtype=np.int32)/weights.shape[1]


def measures(logits,cal,w,c,cfg,direction):
    target = TARGETS.index(direction)+1
    held = 3-target
    roles = [('fpr',0),('seen',target),('held',held)]
    data = {}
    for alpha,rank in cfg['strict_greater_ranks'].items():
        for mode,threshold in [('fixed',np.full(len(w),np.sort(cal)[-rank])),
                               ('recalibrated',resampled_cutoff(cal,c,float(alpha)))]:
            for role,j in roles:
                data[f'{alpha}/{mode}/{role}'] = decision_rate(logits[j],threshold,w)
    match = np.concatenate([matched(logits,part,.05) for part in np.array_split(w,32)]).T
    require(np.allclose(match[0],.05,atol=1e-12,rtol=0), 'Matched-FPR denominator')
    for role,j in roles[1:]:
        data[f'matched5/{role}'] = match[j]
        data[f'auroc/{role}'] = auc_draws(logits[0],logits[j],w)
    return data


def contrasts(raw):
    out = {}
    metrics = tuple(raw['i1d1','H','O'])
    for arm in ARMS:
        for h in HEADS:
            out[f'{arm}/macro/{h}'] = {metric:(raw[arm,'H',h][metric]+raw[arm,'W',h][metric])/2
                                      for metric in metrics}
    for (arm,d,h), values in raw.items():
        out[f'{arm}/{d}/{h}'] = values
    for arm in ARMS:
        for d in (*TARGETS,'macro'):
            for one,two in [('P','O'),('P','Z'),('Z','O')]:
                a,b = (out[f'{arm}/{d}/{h}'] for h in (one,two))
                out[f'{arm}/{d}/{one}-{two}'] = {k:a[k]-b[k] for k in metrics}
    for d in (*TARGETS,'macro'):
        a,b = (out[f'{arm}/{d}/P-O'] for arm in ARMS)
        out[f'arm_difference/{d}/P-O'] = {k:a[k]-b[k] for k in metrics}
    return out


def transitions(cfg,scores,pos,w,seed):
    result = {}
    n = w.shape[1]
    for d in TARGETS:
        seen = TARGETS.index(d)+1
        held = 3-seen
        held_name = TARGETS[held-1]
        for alpha,rank in cfg['strict_greater_ranks'].items():
            strata = {}
            for arm in ARMS:
                def hit(head,role):
                    series = [scores[s,d,arm][head] for s in cfg['seeds']]
                    return np.asarray([dev[pos[role]]>np.sort(cal)[-rank] for cal,dev in series])
                old_held = hit('O',held)
                old_seen = hit('O',seen)
                new_held = hit('P',held)
                lost = old_seen & ~old_held
                neither = ~old_seen & ~old_held
                recovered = ~old_held & new_held
                new_miss = old_held & ~new_held
                require(np.array_equal(recovered.sum(1), (recovered&lost).sum(1)+(recovered&neither).sum(1))
                        and np.array_equal(new_held.sum(1)-old_held.sum(1),recovered.sum(1)-new_miss.sum(1)),
                        'Net recovered minus new misses must close')
                strata[arm] = dict(lost=lost,neither=neither,lost_recovered=lost&new_held,
                    neither_recovered=neither&new_held,recovered=recovered,new_miss=new_miss,
                    old_held=old_held,new_held=new_held)
            shared = ~strata[ARMS[0]]['old_held'] & ~strata[ARMS[1]]['old_held']
            for arm, events in strata.items():
                events.update(shared_missed=shared,shared_recovered=shared&events['new_held'])
                tab = {}
                for label,mask in events.items():
                    if label in ('old_held','new_held'):
                        continue
                    values = mask.astype(np.float64) @ w.T / n
                    tab[label] = dict(**summarize(values,seed),count=int(mask.sum()))
                tab['denominator'] = int(shared.size)
                tab['shared_recovery_conditional'] = tab['shared_recovered']['count']/tab['shared_missed']['count']
                result[f'{d}->{held_name}/{arm}/{alpha}'] = tab
    return result


def evaluate(root,cfg,key,source,scores):
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    all_panels = {}
    for panel in ('989','993'):
        print('B6 bootstrap',panel,flush=True)
        pos = panel_positions(source,panel)
        w,c,seed = [counts(rng,i,cfg['bootstrap_draws']) for i in
                    (int(panel),cfg['calibration'],len(cfg['seeds']))]
        matrix = {}
        for arm in ARMS:
            for d in TARGETS:
                for head in HEADS:
                    per_seed = [measures(dev[pos],cal,w,c,cfg,d) for cal,dev in
                                (scores[s,d,arm][head] for s in cfg['seeds'])]
                    matrix[arm,d,head] = {k:np.stack([x[k] for x in per_seed]) for k in per_seed[0]}
        table = {k:{m:summarize(values,seed) for m,values in stats.items()}
                 for k,stats in contrasts(matrix).items()}
        switches = transitions(cfg,scores,pos,w,seed)
        for arm in ARMS:
            for d in TARGETS:
                held_name = 'W' if d=='H' else 'H'
                for alpha in cfg['strict_greater_ranks']:
                    data = switches[f'{d}->{held_name}/{arm}/{alpha}']
                    actual = (data['recovered']['count']-data['new_miss']['count'])/data['denominator']
                    require(abs(actual-table[f'{arm}/{d}/P-O'][f'{alpha}/fixed/held']['point'])<1e-12,
                            'Transition net does not reproduce the head contrast')
        all_panels[panel] = dict(operating_points=table,transitions=switches)

    b4 = read_json(Path(cfg['read_only']['input_run'])/'result.json')
    max_original_error = 0.
    for panel,entry in all_panels.items():
        for arm in ARMS:
            for d in TARGETS:
                old = b4['results'][panel]['cells'][f'{d}|{arm}|D|original']
                seen,held = ('hunyuan','wan') if d=='H' else ('wan','hunyuan')
                for alpha in cfg['strict_greater_ranks']:
                    for role,generator in [('fpr','real'),('seen',seen),('held',held)]:
                        values = entry['operating_points'][f'{arm}/{d}/O'][f'{alpha}/fixed/{role}']['per_seed']
                        reference = old[f'{alpha}|fixed|{generator}']['per_seed']
                        max_original_error = max(max_original_error,float(np.max(np.abs(np.asarray(values)-reference))))
    require(max_original_error<=1e-12, 'B4 operating-point reproduction')
    # Reproduction against B5 counts uses these same original predictions, already joined by global row.
    expected_shared = {'989':{'H':10315,'W':10705},'993':{'H':10346,'W':10760}}
    expected_losses = {'989':{'H':3429-966,'W':4764-774},'993':{'H':3460-969,'W':4801-774}}
    for panel in expected_shared:
        for target in TARGETS:
            transitions_table = all_panels[panel]['transitions']
            other = 'W' if target=='H' else 'H'
            require(transitions_table[f'{other}->{target}/i1d1/0.05']['shared_missed']['count']==
                    expected_shared[panel][target], 'B5 shared miss count')
            points = all_panels[panel]['operating_points']
            seen = points[f'i1d1/{target}/O']['0.05/fixed/seen']['point']
            held = points[f'i1d1/{other}/O']['0.05/fixed/held']['point']
            require(abs(seen-held-expected_losses[panel][target]/(int(panel)*len(cfg['seeds'])))<1e-12,
                    'B4 original migration loss reproduction')
    return all_panels, max_original_error


def gates(cfg, panels):
    table = panels['989']['operating_points']
    other = panels['993']['operating_points']
    main = '0.05/fixed/held'
    def stat(arm,d,contrast,metric=main,t=table):
        return t[f'{arm}/{d}/{contrast}'][metric]
    def point(arm,d,contrast,metric=main,t=table):
        return stat(arm,d,contrast,metric,t)['point']
    lead = stat('i1d1','macro','P-O')
    primary = dict(minimum=lead['point']>=cfg['min_primary'],lower_positive=lead['ci95'][0]>0,
        both_directions=all(point('i1d1',d,'P-O')>0 for d in TARGETS),
        fpr_each=all(point('i1d1',d,'P-O','0.05/fixed/fpr')<=cfg['max_each_fpr_increase'] for d in TARGETS),
        seen=point('i1d1','macro','P-O','0.05/fixed/seen')>=-cfg['max_seen_macro_recall_loss'],
        matched=point('i1d1','macro','P-O','matched5/held')>0,
        recalibrated=point('i1d1','macro','P-O','0.05/recalibrated/held')>0,
        sensitivity=point('i1d1','macro','P-O',t=other)>0)
    controls = dict(pre_gate_lower=stat('i1d1','macro','P-Z')['ci95'][0]>0,
        pre_gate_directions=all(point('i1d1',d,'P-Z')>0 for d in TARGETS),
        arm_difference_lower=stat('arm_difference','macro','P-O')['ci95'][0]>0,
        arm_difference_directions=all(point('arm_difference',d,'P-O')>0 for d in TARGETS),
        continuous_positive=all(point('i1d0',d,'P-O')>0 for d in TARGETS),
        refit_also_positive=all(point('i1d1',d,'Z-O')>0 for d in TARGETS))
    return dict(pass_primary=all(primary.values()),primary=primary,controls=controls)


def main(root):
    started = perf_counter()
    cfg,key = context(root)
    source = load_inputs(root,key)
    scores = read_scores(root,cfg,key,source)
    panels,error = evaluate(root,cfg,key,source,scores)
    report(root/'analysis.json',dict(**key,input_sha256=sha(root/'inputs.json'),
        analysis_source_commit=os.environ.get('B6_ANALYSIS_SOURCE_COMMIT','working-tree'),
        original_b4_max_error=error,draws=cfg['bootstrap_draws'],panels=panels,
        decision=gates(cfg,panels),seconds=perf_counter()-started))


if __name__=='__main__':
    main(Path(sys.argv[1]))
