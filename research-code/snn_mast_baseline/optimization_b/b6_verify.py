"""Direct counting verifier, independent of the primary B6 statistics code."""

from pathlib import Path
import os
import sys
from time import perf_counter

from b3_data import report
from b6_data import ARMS, HEADS, TARGETS, cells, context, load_inputs, name
from readout import read_json, require, sha
import numpy as np


def matched_direct(real, fake, weight):
    permutation = np.argsort(-real,kind='stable')
    values = real[permutation]
    order_mass = weight[:,permutation].cumsum(axis=1)
    budget = real.size/20
    threshold = values[(order_mass<budget).sum(axis=1)]
    above = real>threshold[:,None]
    equal = real==threshold[:,None]
    excess = (budget-np.sum(weight*above,axis=1))/np.sum(weight*equal,axis=1)
    return (np.sum(weight*(fake>threshold[:,None]),axis=1)+
            excess*np.sum(weight*(fake==threshold[:,None]),axis=1))/real.size


def roc_point(real, fake):
    negative = np.sort(real)
    low = np.searchsorted(negative,fake,side='left')
    high = np.searchsorted(negative,fake,side='right')
    return (low+high).sum()/(2*len(real)*len(fake))


def verify_panel(root,cfg,source,panel,entry,rng):
    n = int(panel)
    size = cfg['bootstrap_draws']
    m = len(cfg['seeds'])
    w,c,sw = [rng.multinomial(k,[1/k]*k,size=size).astype(np.int16)
              for k in (n,400,m)]
    layout = np.asarray(source['layouts'][panel])
    dev = np.asarray(source['dev'])
    require(np.array_equal(dev[np.searchsorted(dev,layout)],layout), 'Independent verifier row indices')
    ix = np.searchsorted(dev,layout)
    original, replacement = {}, {}
    numbers = {}
    num_checks = 0
    max_error = 0.

    def check(a,b):
        nonlocal num_checks,max_error
        x,y = np.asarray(a),np.asarray(b)
        require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid verifier values')
        error = float(np.max(np.abs(x-y)))
        require(error<=1e-12, f'B6 independent check mismatch {error}')
        max_error = max(max_error,error)
        num_checks += x.size

    main = entry['operating_points']
    for seed,d,arm in cells(cfg):
        slot = cfg['seeds'].index(seed)
        seen = TARGETS.index(d)+1
        held = 3-seen
        saved = root/'models'/name((seed,d,arm))
        require(sha(saved/'scores.npz')==read_json(saved/'scores.json')['data_sha256'], 'Independent score identity')
        with np.load(saved/'scores.npz',allow_pickle=False) as data:
            require(np.array_equal(data['dev_indices'],dev) and np.array_equal(data['cal_indices'],source['cal']),
                    'Independent frozen score axes')
            for h in HEADS:
                logits = data[h+'_dev'][ix]
                cal = data[h+'_cal']
                target = main[f'{arm}/{d}/{h}']
                arr = {}
                order = np.argsort(-cal,kind='stable')
                cum = c[:,order].cumsum(axis=1,dtype=np.int32)
                for alpha,rank in cfg['strict_greater_ranks'].items():
                    cut = sorted(cal,reverse=True)[rank-1]
                    cut_draw = cal[order[(cum<rank).sum(axis=1)]]
                    hit = logits>cut
                    if h=='O':
                        original[seed,d,arm,alpha] = hit
                    if h=='P':
                        replacement[seed,d,arm,alpha] = hit
                    for role,index in [('fpr',0),('seen',seen),('held',held)]:
                        k = f'{alpha}/fixed/{role}'
                        check(np.count_nonzero(hit[index])/n,target[k]['per_seed'][slot])
                        arr[k] = w@hit[index].astype(np.int16)/n
                        k = f'{alpha}/recalibrated/{role}'
                        check(np.count_nonzero(hit[index])/n,target[k]['per_seed'][slot])
                        arr[k] = np.sum(w*(logits[index]>cut_draw[:,None]),axis=1)/n
                for role,index in [('seen',seen),('held',held)]:
                    matched = np.concatenate([matched_direct(logits[0],logits[index],p) for p in np.array_split(w,32)])
                    check(matched_direct(logits[0],logits[index],np.ones((1,n),dtype=np.int16))[0],
                          target[f'matched5/{role}']['per_seed'][slot])
                    check(roc_point(logits[0],logits[index]),target[f'auroc/{role}']['per_seed'][slot])
                    arr[f'matched5/{role}'] = matched
                numbers[arm,d,h,seed] = arr

    for target_i,target in enumerate(TARGETS,1):
        held_i = 3-target_i
        held_name = TARGETS[held_i-1]
        for alpha in cfg['strict_greater_ranks']:
            for arm in ARMS:
                events = {label:[] for label in ('lost','neither','lost_recovered','neither_recovered',
                          'recovered','new_miss','shared_missed','shared_recovered')}
                for seed in cfg['seeds']:
                    seen = original[seed,target,arm,alpha][target_i]
                    held = original[seed,target,arm,alpha][held_i]
                    now = replacement[seed,target,arm,alpha][held_i]
                    shared = (~original[seed,target,ARMS[0],alpha][held_i] &
                              ~original[seed,target,ARMS[1],alpha][held_i])
                    for label, event in zip(events,(seen&~held,~seen&~held,seen&~held&now,
                          ~seen&~held&now,~held&now,held&~now,shared,shared&now),strict=True):
                        events[label].append(int(np.count_nonzero(event)))
                summary = entry['transitions'][f'{target}->{held_name}/{arm}/{alpha}']
                for label,values in events.items():
                    check(sum(values),summary[label]['count'])
                    check(np.asarray(values)/n,summary[label]['per_seed'])
                net = (summary['recovered']['count']-summary['new_miss']['count'])/summary['denominator']
                check(net,main[f'{arm}/{target}/P-O'][f'{alpha}/fixed/held']['point'])

    def verify_interval(key, field, per_seed_draws):
        stats = main[key][field]
        ci = np.quantile((np.asarray(per_seed_draws)*sw.T).sum(axis=0)/m,[.025,.975])
        check(ci,stats['ci95'])
        estimates = np.asarray(stats['per_seed'])
        check(estimates.mean(),stats['point'])
        check([(np.delete(estimates,i)).mean() for i in range(len(estimates))],stats['leave_one_seed_out'])

    sample = next(iter(numbers.values()))
    for k in sample:
        def gain(arm,d,h1,h2):
            return np.stack([numbers[arm,d,h1,s][k]-numbers[arm,d,h2,s][k] for s in cfg['seeds']])
        for arm in ARMS:
            for one,two in [('P','O'),('P','Z'),('Z','O')]:
                direct = [gain(arm,d,one,two) for d in TARGETS]
                for d,x in zip(TARGETS,direct,strict=True):
                    verify_interval(f'{arm}/{d}/{one}-{two}',k,x)
                verify_interval(f'{arm}/macro/{one}-{two}',k,(direct[0]+direct[1])/2)
        vals = [gain('i1d1',d,'P','O')-gain('i1d0',d,'P','O') for d in TARGETS]
        for d,x in zip(TARGETS,vals,strict=True):
            verify_interval(f'arm_difference/{d}/P-O',k,x)
        verify_interval('arm_difference/macro/P-O',k,(vals[0]+vals[1])/2)
    return dict(numeric_checks=num_checks,max_abs_error=max_error)


def main(root):
    started = perf_counter()
    cfg,key = context(root)
    source = load_inputs(root,key)
    data = read_json(root/'analysis.json')
    require(data['input_sha256']==sha(root/'inputs.json') and data['draws']==cfg['bootstrap_draws'],
            'Independent analysis identity')
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    panels = {panel:verify_panel(root,cfg,source,panel,data['panels'][panel],rng) for panel in ('989','993')}
    report(root/'verified.json',dict(**key,analysis_sha256=sha(root/'analysis.json'),panels=panels,
                                    analysis_source_commit=os.environ.get('B6_ANALYSIS_SOURCE_COMMIT','working-tree'),
                                    seconds=perf_counter()-started))


if __name__=='__main__':
    main(Path(sys.argv[1]))
