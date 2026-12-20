"""Summarize compact layer diagnostics and native support without running models."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from ar1_panel import ARMS
from ar1_run import RUN, load_panel, verify_shard
from audit_primary import auc_rank
from core import ROLES, read, report, require, sha

EVENTS = ('new_error', 'corrected', 'stable_correct', 'stable_error')
OPERATORS = ('laplace', 'edge', 'chroma', 'rgb_difference', 'second_difference',
             'xclip_displacement', 'xclip_curvature')


def quantiles(x):
    return np.quantile(x, (.1, .5, .9)).tolist()


def native_inputs(main, config_path):
    native = {}
    scratch_peaks = []
    for ancestor, group in main.items():
        entry = RUN/'rgb'/f'{min(group.values())}.json'
        raw = verify_shard(entry, entry.with_suffix('.npz'), config_path)
        require(raw['ancestor']==ancestor and len(raw['videos'])==3
                and {v['role'] for v in raw['videos']}==set(ROLES),
                'Native receipt is not an eligible triplet')
        native[ancestor] = {v['role']:v for v in raw['videos']}
        scratch_peaks.append(sum(v['temp_peak_bytes'] for v in raw['videos']))
    by_role = {role:[group[role] for group in native.values()] for role in ROLES}
    return native, by_role, max(scratch_peaks)


def support(by_role, crf):
    source_by_role = {}
    formats = {}
    fields = {
        'motion_mae': lambda row:row['motion_mae'],
        'model_rgb_mae': lambda row:row['outputs'][crf]['mae'],
        'model_rgb_mse': lambda row:row['outputs'][crf]['mse'],
        'source_bitrate': lambda row:row['source_bitrate'],
        'encoded_bitrate': lambda row:row['outputs'][crf]['bitrate'],
    }
    ranges = {}
    for r, rows in by_role.items():
        source_by_role[r] = dict(Counter(str(x['source']) for x in rows))
        formats[r] = dict(Counter(
            '|'.join(map(str,(x['geometry']['width'],x['geometry']['height'],
                              x['geometry']['pix_fmt'],x['source_rate'],x['source_codec'])))
            for x in rows))
    for key, getter in fields.items():
        vectors = [np.asarray([getter(row) for row in by_role[r]]) for r in ROLES]
        marginal = [quantiles(x) for x in vectors]
        lo,hi = max(x[0] for x in marginal),min(x[-1] for x in marginal)
        within = [(x>=lo)&(x<=hi) for x in vectors]
        ranges[key] = dict(role_quantiles=dict(zip(ROLES,marginal)),
                           common_interval=[lo,hi] if lo<=hi else None,
                           covered_by_role=dict(zip(ROLES,(int(x.sum()) for x in within))),
                           covered_triplets=int(np.logical_and.reduce(within).sum()))
    return dict(sources=source_by_role, formats=formats,
                common_native_formats=sorted(set.intersection(*(set(x) for x in formats.values()))),
                measured_support=ranges)


def masks(before, after):
    return before & ~after, ~before & after, before & after, ~before & ~after


def group_summary(values, event_masks):
    return {event:dict(n=int(m.sum()), quantiles=quantiles(values[m]) if m.any() else None)
            for event,m in zip(EVENTS, event_masks, strict=True)}


def stratified_delta(values, new, stable, strata):
    terms = []
    for k in np.unique(strata):
        a, b = values[new & (strata==k)], values[stable & (strata==k)]
        if len(a) and len(b):
            terms.append((len(a),float(a.mean()-b.mean())))
    total=sum(n for n,_ in terms)
    return dict(overlap_new_errors=total, estimate=(sum(n*x for n,x in terms)/total if total else None))


def stage_arrays(source):
    for key in source.files:
        if not key.endswith('_mae'):
            continue
        name=key[:-4]
        observed, rms = source[key], source[name+'_rms']
        view_key = name+'_view_rms'
        magnitude = source[view_key] if view_key in source else None
        if name=='operator':
            for j, op in enumerate(OPERATORS):
                yield op, observed[:,:,j], rms[:,:,j], magnitude[:,:,j] if magnitude is not None else None
        else:
            yield name, observed, rms, magnitude


def scalar_auc(values):
    n=values.shape[-1]
    ix=np.arange(n); unit=np.ones((1,n),dtype=np.int64)
    return np.array([np.mean([auc_rank(view[0], view[j], ix, ix, unit)[0] for j in (1,2)])
                     for view in values])


def examine(model_output, expected, row_order, doses):
    with np.load(model_output, allow_pickle=False) as src:
        require(np.array_equal(src['indices'],expected), 'Diagnostic endpoint indices changed')
        ix=np.searchsorted(expected,row_order)
        logits=src['logits'][ix]
        cut=float(np.sort(src['calibration'])[-21])
        cal=src['calibration']
        scale=max(float(np.quantile(cal,.75)-np.quantile(cal,.25)),1e-8)
        margin=np.abs(logits[:,:,0]-cut)/scale
        output={}
        for v, setting in ((1,'23'),(2,'32')):
            by_role_masks=[]
            for j in range(3):
                before=(logits[j,:,0]>cut)==bool(j)
                after=(logits[j,:,v]>cut)==bool(j)
                by_role_masks.append(masks(before, after))
            strata=2*(margin>np.median(margin,axis=1,keepdims=True)) + (
                doses[setting]>np.median(doses[setting],axis=1,keepdims=True))
            stats={}
            for name, delta, clean_rms, magnitude in stage_arrays(src):
                d = delta[ix][:,:,v]
                denom=np.maximum(np.median(clean_rms[ix][:,:,0],axis=1,keepdims=True),1e-8)
                z=d/denom
                entry={role:dict(groups=group_summary(z[j],by_role_masks[j]),
                    stratified_new_minus_stable=stratified_delta(z[j],by_role_masks[j][0],
                        by_role_masks[j][2],strata[j])) for j,role in enumerate(ROLES)}
                if magnitude is not None:
                    values=magnitude[ix].transpose(2,0,1)
                    auc=scalar_auc(values)
                    if auc[0]<.5:
                        auc=1-auc
                    entry['scalar_auc']=[float(auc[0]),float(auc[v])]
                if name+'_flip' in src:
                    rates=src[name+'_flip'][ix][:,:,v]
                    entry['level_flip_by_role']={r:group_summary(rates[j],by_role_masks[j])
                                                  for j,r in enumerate(ROLES)}
                levels=[f'{name}_level{k}' for k in range(5)]
                if all(k in src for k in levels):
                    entry['level_fraction_by_role']={r:[
                        [float(src[k][ix][j,:,frame].mean()) for k in levels] for frame in (0,v)]
                        for j,r in enumerate(ROLES)}
                stats[name]=entry
            logit_loss = (logits[:,:,0]-logits[:,:,v])*np.array([-1,1,1])[:,None]/scale
            output[setting]=dict(stages=stats,
                normalized_adverse_logit_shift={r:group_summary(logit_loss[j],by_role_masks[j])
                                                for j,r in enumerate(ROLES)})
        return output


def main(config_path, out):
    start=perf_counter()
    config=read(config_path)
    _,_,panels,_=load_panel(config)
    expected=panels['993']['indices']
    result={}
    for name,panel in panels.items():
        groups=dict(sorted(panel['groups'].items()))
        native,by_role,peak=native_inputs(groups,config_path)
        order=np.array([[g[r] for g in groups.values()] for r in ROLES],dtype='<i8')
        dose={crf:np.array([[g[r]['outputs'][crf]['mae'] for g in native.values()]
            for r in ROLES]) for crf in ('23','32')}
        stats={}
        for seed in config['diagnostic_seeds']:
            stats[str(seed)]={}
            for arm in ARMS:
                f=RUN/'diagnostic-scores'/f'{seed}-{arm}.npz'
                verify_shard(f.with_suffix('.json'),f,config_path)
                stats[str(seed)][arm]=examine(f,expected,order,dose)
        result[name]=dict(ancestors=len(groups),stats=stats,
            support={crf:support(by_role,crf) for crf in ('23','32')},
            temporary_bytes_upper_bound=peak)
    report(out,dict(config_sha256=sha(config_path),panels=result,cpu_wall_s=perf_counter()-start))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    main(args.config,args.output)
