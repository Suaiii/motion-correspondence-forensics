"""Paired B9 comparison with frozen per-model calibration and B4 ROC conventions."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from analyze import counts, summary_stats
from b3_data import report
from b3_evaluate import metric_table
from b9_common import dataset, original_scores, score_paths, setup
from readout import require

METHODS = ('D','random','hard')
PAIRS = (('hard','D'),('hard','random'),('random','D'))
ROLES = ('real','seen','held')


def decisions(cal, logits, rank):
    return logits > np.sort(cal)[-rank]


def compare_panel(root, prior, contract, refs, panel, layout, cal, dev, rng):
    n = int(panel)
    seeds, directions, arms = (contract[k] for k in ('seeds','train_sources','arms'))
    draws = contract['bootstrap']['draws']
    dev_w, cal_w, seed_w = (counts(rng,size,draws) for size in (n,len(cal),len(seeds)))
    cells, values, swaps = {}, {}, {}
    for ai, di, si in product(range(len(arms)),range(len(directions)),range(len(seeds))):
        seed, direction, arm = seeds[si],directions[di],arms[ai]
        indices = layout if direction=='H' else layout[[0,2,1]]
        ix = np.searchsorted(dev,indices)
        require(np.array_equal(dev[ix],indices), 'Panel score indexing')
        archived = {}
        for method,path in score_paths(root,prior,seed,direction,arm).items():
            calibration, logits = original_scores(path,cal,dev)
            logits = logits[ix]
            archived[method] = calibration,logits
            stats = metric_table(logits,calibration,dev_w,cal_w)
            selected = {}
            mapping = dict(fpr='fpr',hunyuan='seen',wan='held')
            for label,array in stats.items():
                kind = label.split(':')
                if kind[-1] != 'macro':
                    kind[-1] = mapping[kind[-1]]
                    selected[':'.join(kind)] = array
            name = f'{seed}-{direction}-{arm}-{method}'
            if method == 'D':
                reference = refs['panels'][panel]['cells'][name]
                for k, label in dict(fpr='0.05:fixed:fpr',seen='0.05:fixed:seen',
                                     held='0.05:fixed:held',held_equal_fpr='matched5:held',held_auroc='auroc:held').items():
                    require(abs(selected[label][0]-reference[k])<1e-12, f'B4 point mismatch {name} {k}')
            cell = {label:float(array[0]) for label,array in selected.items()}
            cell['thresholds'] = {str(rank):float(np.sort(calibration)[-rank]) for rank in (21,5)}
            cell['integer_counts'] = {k:{role:int(v.sum()) for role,v in
                zip(ROLES,decisions(calibration,logits,rank),strict=True)} for k,rank in [('5',21),('1',5)]}
            cells[name] = cell
            values[ai,di,si,method] = selected
        for candidate,control in PAIRS:
            for alpha,rank in ((5,21),(1,5)):
                after,before = [decisions(*archived[method],rank) for method in (candidate,control)]
                for row,label in enumerate(ROLES):
                    plus = int((after[row]&~before[row]).sum())
                    minus = int((before[row]&~after[row]).sum())
                    require(plus-minus == int(after[row].sum())-int(before[row].sum()), 'Decision count closure')
                    swaps[f'{seed}-{direction}-{arm}/{candidate}-{control}/{alpha}/{label}'] = {
                        'denominator':n,
                        'added_false_positives' if label=='real' else 'rescued':plus,
                        'corrected_false_positives' if label=='real' else 'new_misses':minus}
    paired = {}
    for candidate,control in PAIRS:
        by_arm = []
        for ai,arm in enumerate(arms):
            by_direction = []
            for di,direction in enumerate(directions):
                rows = [values[ai,di,si,candidate] for si in range(len(seeds))]
                base = [values[ai,di,si,control] for si in range(len(seeds))]
                group = {label:np.stack([x[label]-y[label] for x,y in zip(rows,base,strict=True)]) for label in rows[0]}
                by_direction.append(group)
                paired[f'{candidate}-{control}/{arm}/{direction}'] = {
                    k:summary_stats(v,seed_w) for k,v in group.items()}
            macro = {k:(by_direction[0][k]+by_direction[1][k])/2 for k in by_direction[0]}
            paired[f'{candidate}-{control}/{arm}/macro'] = {k:summary_stats(v,seed_w) for k,v in macro.items()}
            by_arm.append(macro)
        paired[f'{candidate}-{control}/interaction/macro'] = {
            k:summary_stats(by_arm[0][k]-by_arm[1][k],seed_w) for k in by_arm[0]}
    return dict(cells=cells, paired=paired, switches=swaps)


def screen(panels,contract,method):
    arm = contract['primary_arm']
    limits = contract['screen_delta_fraction']
    held, fpr, seen = ('0.05:fixed:'+name for name in ('held','fpr','seen'))
    p = panels['989']['paired']
    macro = p[f'{method}-D/{arm}/macro']
    controls = [p[f'{method}-D/{arm}/{d}'] for d in contract['train_sources']]
    return dict(
        held_macro=macro[held]['mean'] >= limits['held_macro_min_inclusive'],
        held_directions=all(x[held]['mean'] > limits['held_each_direction_strictly_above'] for x in controls),
        positive_seeds=macro[held]['positive_pairs'] >= limits['positive_seed_count_min'],
        fpr=all(x[fpr]['mean'] <= limits['fpr_each_direction_max_inclusive'] for x in controls),
        seen=macro[seen]['mean'] >= limits['seen_macro_min_inclusive'],
        equal_fpr=macro['matched5:held']['mean'] > limits['equal_5fpr_held_macro_strictly_above'],
        panel993=panels['993']['paired'][f'{method}-D/{arm}/macro'][held]['mean'] >
                 limits['panel993_held_macro_strictly_above'])


def main(root):
    _, contract, refs, prior, key = setup(root)
    _,_,_,_,layouts,cal,dev = dataset(prior)
    rng = np.random.default_rng(contract['bootstrap']['seed'])
    panels = {p:compare_panel(root,prior,contract,refs,p,layouts[p],cal,dev,rng) for p in ('989','993')}
    tests = {method:screen(panels,contract,method) for method in ('hard','random')}
    primary = panels['989']['paired'][f'hard-random/{contract["primary_arm"]}/macro']
    tests['hard']['wins_random'] = primary['0.05:fixed:held']['mean'] > contract['screen_delta_fraction'][
        'specific_vs_control_held_macro_strictly_above']
    report(root/'analysis.json',dict(**key,draws=contract['bootstrap']['draws'], panels=panels, gates=tests,
                                    recommend_hard_replication=all(tests['hard'].values())))


if __name__=='__main__':
    main(Path(sys.argv[1]))
