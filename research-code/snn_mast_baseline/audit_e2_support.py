"""Score-blind E2 support audit from existing native timing receipts."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit_native_windows import file_hash, read_jsonl

ROLES = ('real', 'HunyuanVideo', 'Wan2.1')


def full_groups(rows, role_key):
    groups = defaultdict(dict)
    for row in rows:
        key = row['ancestor_id']; role = role_key(row)
        if role in groups[key]: raise ValueError('Duplicate role inside ancestor')
        groups[key][role] = row
    return [rows for rows in groups.values() if set(rows) == set(ROLES)]


def subsets():
    for n in (1, 2, 3): yield from combinations(ROLES,n)


def q(values):
    return np.quantile(values,[.1,.5,.9]).tolist()


def tag(stream):
    degree = tuple(item['rotation'] for item in stream.get('side_data_list',[]) if 'rotation' in item)
    return tuple(stream.get(k,'unknown') for k in ('width','height','sample_aspect_ratio','pix_fmt'))+degree


def native_schedule(row):
    source = row['stream']; base = Fraction(source['time_base']); zero = row['window_start_pts']
    return str(Fraction(source['avg_frame_rate'])), tuple(str((i-zero)*base) for i in row['dense_pts'])


def coverage(groups, condition, ns):
    total = sum(condition(g,s) for g in groups for s in [ns])
    return dict(count=total, denominator=len(groups), fraction=total/len(groups))


def same(values): return len(set(values))==1


def native(groups):
    report={}
    for keys in subsets():
        if len(keys)==1: continue
        def conditions(g,k):
            t=[native_schedule(g[r]) for r in k]; src=[g[r]['stream'] for r in k]
            fps=same(z[0] for z in t); selected_pts=same(z[1] for z in t)
            shape=same(tag(z) for z in src); codec=same(z['codec_name'] for z in src)
            return dict(fps=fps, relative_selected_pts=selected_pts, geometry=shape, codec_family=codec,
                        fps_and_pts=fps and selected_pts, fps_pts_geometry_codec=fps and selected_pts and shape and codec)
        report['+'.join(keys)]={m:coverage(groups,lambda g,k:conditions(g,k)[m],keys) for m in conditions(groups[0],keys)}
    by_role={g:{} for g in ROLES}
    for g in ROLES:
        stream=[r[g]['stream'] for r in groups]
        by_role[g]=dict(fps={str(k):v for k,v in Counter(s['avg_frame_rate'] for s in stream).items()},
            time_base=dict(Counter(s['time_base'] for s in stream)), codec_family=dict(Counter(s['codec_name'] for s in stream)),
            geometry={str(k):v for k,v in Counter(tag(s) for s in stream).items()},
            qualified_one_second=len(stream))
    return dict(complete=len(groups),support=report,by_role=by_role,
                limitation='Selected audit PTS are necessary checks, not complete native bracket histories. Codec family is not encoding history.')


def dose(groups, gate):
    def qualifies(row):
        return (row['mean_shift_mae']>=gate['min_shift_mae'] and all(p['post_exact_repeat']==0 for p in row['phases']))
    quantiles={r:q([g[r]['mean_shift_mae'] for g in groups]) for r in ROLES}
    lo=max(v[0] for v in quantiles.values()); hi=min(v[2] for v in quantiles.values())
    def in_support(row): return qualifies(row) and lo<=row['mean_shift_mae']<=hi
    ret={}
    for keys in subsets():
        local_lo=max(quantiles[r][0] for r in keys); local_hi=min(quantiles[r][2] for r in keys)
        ret['+'.join(keys)]=dict(in_global_intersection=coverage(groups,lambda g,k:all(in_support(g[r]) for r in k),keys),
            pair_or_role_intersection=[local_lo,local_hi],in_pair_or_role_intersection=coverage(groups,
                lambda g,k:all(qualifies(g[r]) and local_lo<=g[r]['mean_shift_mae']<=local_hi for r in k),keys))
    proxies={}
    for r in ROLES:
        rr=[g[r] for g in groups]
        motion=np.array([x['native_near_repeats']/max(len(x['pts_seconds'])-1,1) for x in rr])
        ds=np.array([x['mean_shift_mae'] for x in rr]); corr=np.corrcoef(motion,ds)[0,1] if motion.std() else None
        proxies[r]=dict(native_near_repeat_fraction_p10_p50_p90=q(motion),
                        dose_pearson_with_native_near_repeat_proxy=corr,
                        dose_below=sum(float(d)<lo for d in ds),dose_above=sum(float(d)>hi for d in ds))
    return dict(complete=len(groups),role_dose_quantiles=quantiles,global_intersection=[lo,hi],support=ret,
                near_repeat_motion_proxy=proxies,limitation='Near-repeat rate proxies low short-interval motion and also depends on native fps; not an independent motion control.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit')
    a=p.parse_args(); c=json.loads(a.config.read_text()); timing=Path(c['pilot_timing']); qualification=Path(c['qualification']); gate=a.config.with_name(c['e2_config'])
    if file_hash(timing)!=c['pilot_timing_sha256'] or file_hash(gate)!=c['e2_config_sha256']:
        raise ValueError('Unexpected previous run or phase configuration')
    old=full_groups([r for r in read_jsonl(timing) if 'error' not in r],lambda r:r['role'])
    clean=full_groups([r for r in read_jsonl(qualification) if r.get('eligible') and r['split']=='development_test'],lambda r:r['archive_role'])
    if len(old)!=60 or len(clean)!=1000: raise ValueError((len(old),len(clean)))
    report=dict(code_commit=a.commit,config_sha256=file_hash(a.config),qualification_sha256=file_hash(qualification),
                native=native(clean),old_dose=dose(old,json.loads(gate.read_text())))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')


if __name__ == '__main__': main()
