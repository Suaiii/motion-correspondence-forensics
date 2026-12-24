"""Direct integer counts, pairwise AUROC and independent fixed-cut bootstrap."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from b3_data import report
from b9_common import dataset, original_scores, score_paths, setup
from readout import read_json, require, sha


def roc_match(real,fake,target=.05):
    budget = target*len(real)
    cut = np.sort(real)[::-1][int(np.ceil(budget))-1]
    share = (budget-np.count_nonzero(real>cut))/np.count_nonzero(real==cut)
    return (np.count_nonzero(fake>cut)+share*np.count_nonzero(fake==cut))/len(real)


def auc(real,fake):
    delta = fake[:,None].astype(np.float64)-real[None,:]
    return (np.count_nonzero(delta>0)+.5*np.count_nonzero(delta==0))/delta.size


def main(root):
    _,cfg,_,prior,key = setup(root)
    _,_,_,_,layouts,cal,dev = dataset(prior)
    model_keys = ('seeds','train_sources','arms')
    seeds,directions,arms = (cfg[k] for k in model_keys)
    a = read_json(root/'analysis.json')
    require(all(a[k]==v for k,v in key.items()), 'Analysis provenance')
    rng = np.random.default_rng(cfg['bootstrap']['seed'])
    num = 0
    maximum = 0.
    def check(left,right):
        nonlocal num,maximum
        error = float(np.max(np.abs(np.asarray(left)-np.asarray(right))))
        require(error < 1e-12, f'Independent difference: {left} != {right}')
        maximum = max(maximum,error)
        num += 1
    for p in ('989','993'):
        n = int(p)
        draw, cal_draw, seed_draw = [rng.multinomial(k,[1/k]*k,size=cfg['bootstrap']['draws'])
                                    for k in (n,len(cal),len(seeds))]
        storage = {}
        panel = a['panels'][p]
        for seed,direction,arm in product(seeds,directions,arms):
            order = [0,1,2] if direction=='H' else [0,2,1]
            idx = np.searchsorted(dev,layouts[p][order])
            require(np.array_equal(dev[idx],layouts[p][order]), 'Independent panel join')
            decisions = {}
            for method,path in score_paths(root,prior,seed,direction,arm).items():
                calibration, flat = original_scores(path,cal,dev)
                scores = flat[idx]
                labels = ('real','seen','held')
                result = panel['cells'][f'{seed}-{direction}-{arm}-{method}']
                for alpha,rank,k in [('0.05',21,'5'),('0.01',5,'1')]:
                    sorted_rows = np.argsort(calibration)[::-1]
                    cutoff = sorted(calibration,reverse=True)[rank-1]
                    check(cutoff,result['thresholds'][str(rank)])
                    mask = scores>cutoff
                    decisions[method,k] = mask
                    for i,label in enumerate(labels):
                        c = int(np.count_nonzero(mask[i]))
                        check(c,result['integer_counts'][k][label])
                        check(c/n,result[f'{alpha}:fixed:'+('fpr' if i==0 else label)])
                    if k=='5':
                        rc = calibration[sorted_rows[(cal_draw[:,sorted_rows].cumsum(axis=1)<rank).sum(axis=1)]]
                        storage[seed,direction,arm,method] = np.column_stack([
                            draw@mask[-1]/n, (draw*(scores[-1]>rc[:,None])).sum(axis=1)/n])
                for i,label in enumerate(labels[1:],1):
                    check(roc_match(scores[0],scores[i]),result[f'matched5:{label}'])
                    check(auc(scores[0],scores[i]),result[f'auroc:{label}'])
            for t,c,k in product(('hard','random'),('D','random'),('1','5')):
                if t==c:
                    continue
                for i,label in enumerate(('real','seen','held')):
                    recorded = panel['switches'][f'{seed}-{direction}-{arm}/{t}-{c}/{k}/{label}']
                    after,before = decisions[t,k][i],decisions[c,k][i]
                    check(int((after & ~before).sum()),recorded['added_false_positives' if i==0 else 'rescued'])
                    check(int((before & ~after).sum()),recorded['corrected_false_positives' if i==0 else 'new_misses'])
        for t,c in (('hard','D'),('hard','random'),('random','D')):
            arm_results = []
            for arm in arms:
                series = [np.stack([storage[s,d,arm,t]-storage[s,d,arm,c] for s in seeds])
                          for d in directions]
                series.append((series[0]+series[1])/2)
                arm_results.append(series[-1])
                for direction,deltas in zip([*directions,'macro'],series,strict=True):
                    table = panel['paired'][f'{t}-{c}/{arm}/{direction}']
                    pooled = np.einsum('ds,sdk->dk',seed_draw,deltas)/len(seeds)
                    for j,mode in enumerate(('fixed','recalibrated')):
                        check(np.percentile(pooled[:,j],[2.5,97.5]),table[f'0.05:{mode}:held']['ci95'])
            table = panel['paired'][f'{t}-{c}/interaction/macro']
            pooled = np.einsum('ds,sdk->dk',seed_draw,arm_results[0]-arm_results[1])/len(seeds)
            for j,mode in enumerate(('fixed','recalibrated')):
                check(np.percentile(pooled[:,j],[2.5,97.5]),table[f'0.05:{mode}:held']['ci95'])
    report(root/'verified.json',dict(**key,numeric_checks=num,max_abs_difference=maximum,
                                    analysis_sha256=sha(root/'analysis.json')))


if __name__=='__main__':
    main(Path(sys.argv[1]))
