"""Score-blind paired sampling admission on a fixed 16 Hz intermediate grid."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import subprocess
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch
from torch.nn.functional import interpolate

from audit_native_windows import file_hash, read_jsonl
from cache_native_pairs import normalize_pixels
from p08_followup import write_json

ROLES=('real','HunyuanVideo','Wan2.1')


def fixed_grid(path, hz, side):
    pts, images = [], []
    with av.open(str(path)) as video:
        stream=video.streams.video[0]; stream.codec_context.thread_count=1
        for frame in video.decode(stream):
            if frame.pts is None or frame.time_base is None: raise ValueError('missing native PTS')
            t=frame.pts*frame.time_base
            if pts and t<=pts[-1]: raise ValueError('nonmonotonic PTS')
            pix=torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2,0,1)
            h,w=pix.shape[-2:]; d=min(h,w); top=(h-d)//2; left=(w-d)//2
            pts.append(t); images.append(pix[:,top:top+d,left:left+d])
            if t-pts[0]>=1: break
    if not pts or pts[-1]-pts[0]<1: raise ValueError('missing full one-second native window')
    if any(x.shape!=images[0].shape for x in images): raise ValueError('changing source geometry')
    pixels=interpolate(torch.stack(images).float(), (side,side), mode='bilinear',align_corners=False,antialias=True)
    grid=[]; weights=[]
    for k in range(hz+1):
        at=pts[0]+Fraction(k,hz); hi=bisect_left(pts,at)
        if hi==0 or pts[hi]==at: grid.append(pixels[hi]); weights.append(Fraction(0)); continue
        w=(at-pts[hi-1])/(pts[hi]-pts[hi-1]); grid.append(torch.lerp(pixels[hi-1],pixels[hi],float(w))); weights.append(w)
    return torch.stack(grid),list(map(str,pts)),list(map(str,weights))


def as_rgb(x):
    return x.clamp(0,255).round().byte().permute(0,2,3,1).contiguous().numpy()


def effect(a,b): return (a-b).abs().mean().item()*255


def process(row,cfg):
    role=row['archive_role']; output=dict(ancestor_id=row['ancestor_id'],sample_id=row['sample_id'],role=role)
    if file_hash(Path(row['path']))!=row['expected_sha256']: raise ValueError('original media digest mismatch')
    try:
        grid,pts,weights=fixed_grid(row['path'],cfg['intermediate_hz'],224)
        zero=grid[1:16:2]; forward=grid[2:17:2]
        if zero.shape!=(8,3,224,224): raise ValueError('wrong common-grid length')
        # Physical arm: one-third of a 16 Hz step, the same across roles.
        offset=Fraction(cfg['phase_seconds']); alpha=float(offset*cfg['intermediate_hz'])
        clean=normalize_pixels(as_rgb(zero))
        optional={}
        try:
            optional['physical_dose']=effect(clean,normalize_pixels(as_rgb(torch.lerp(zero,forward,alpha))))
        except (ValueError,subprocess.SubprocessError) as exc:
            optional['physical_error']=str(exc)
        # Equal-dose arm: same magnitude target, intentionally different effective offset by clip.
        cap=(forward-zero).abs().mean().item(); target=cfg['dose_target']; reachable=cap>=target
        applied=target/cap if reachable else 1.0
        try:
            optional['dose_arm_value']=effect(clean,normalize_pixels(as_rgb(torch.lerp(zero,forward,applied))))
        except (ValueError,subprocess.SubprocessError) as exc:
            optional['dose_error']=str(exc)
        motion=effect(clean[1:],clean[:-1])
        return dict(**output,**optional,dose_target_reachable=reachable,
                    applied_offset_sec=applied/cfg['intermediate_hz'],normalized_motion=motion,
                    pts_native=pts,interpolation_weights=weights,clean_anchor_pts=[str(Fraction(k,16)) for k in range(1,16,2)])
    except (ValueError,av.error.FFmpegError,subprocess.SubprocessError) as exc:
        return dict(**output,error=str(exc))


def summarize(rows,n,cfg):
    indexed={r:[] for r in ROLES}; groups=defaultdict(dict)
    for row in rows:
        groups[row['ancestor_id']][row['role']]=row
        if 'error' not in row: indexed[row['role']].append(row)
    if len(groups)!=n or any(len(g)!=3 for g in groups.values()): raise ValueError('unexpected selection cardinality')
    valid=lambda row:'error' not in row
    def q(rr,k):
        available=[r[k] for r in rr if k in r]
        return np.quantile(available,[.1,.5,.9]).tolist() if available else None
    doses={r:q(v,'physical_dose') for r,v in indexed.items()}
    adequate=lambda row:valid(row) and 'physical_dose' in row and row['physical_dose']>=cfg['minimum_mae']
    equal=lambda row:valid(row) and 'dose_arm_value' in row and row['dose_target_reachable'] and abs(row['dose_arm_value']-cfg['dose_target'])<=cfg['dose_tolerance']
    each={r:dict(decoded=len(v),physical_effective=sum(adequate(x) for x in v),equal_effective=sum(equal(x) for x in v),
                motion_p10_median_p90=q(v,'normalized_motion'),physical_dose_p10_median_p90=doses[r],
                equal_dose_p10_median_p90=q(v,'dose_arm_value'),dose_offset_p10_median_p90=q(v,'applied_offset_sec')) for r,v in indexed.items()}
    candidates={}
    for keys in [('real','HunyuanVideo'),('real','Wan2.1'),ROLES]:
        r0=None if any(doses[r] is None for r in keys) else [max(doses[r][0] for r in keys),min(doses[r][2] for r in keys)]
        physical=sum(bool(r0) and all(adequate(g[r]) and r0[0]<=g[r]['physical_dose']<=r0[1] for r in keys) for g in groups.values())
        ed=sum(all(equal(g[r]) for r in keys) for g in groups.values())
        threshold=cfg['minimum_joint_fraction']*n; m=cfg['minimum_role_fraction']*n
        candidates['+'.join(keys)]=dict(common_dose_range=r0,physical_supported=physical,equal_supported=ed,
            physical_pass=physical>=threshold and all(each[r]['physical_effective']>=m for r in keys),
            equal_pass=ed>=threshold and all(each[r]['equal_effective']>=m for r in keys))
    return dict(requested=n,errors={k:dict(Counter(r['role'] for r in rows if k in r))
        for k in ('error','physical_error','dose_error')},roles=each,comparisons=candidates)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); args=p.parse_args()
    start=perf_counter(); c=json.loads(args.config.read_text()); torch.set_num_threads(2)
    qa,timing=Path(c['qualification']),Path(c['excluded_timing'])
    if file_hash(qa)!=c['qualification_sha256'] or file_hash(timing)!=c['excluded_timing_sha256']:
        raise ValueError('source qualification or selection exclusion changed')
    if c['intermediate_hz']!=16 or Fraction(c['phase_seconds'])!=Fraction(1,48): raise ValueError('time grid not registered')
    used={r['ancestor_id'] for r in read_jsonl(timing)}; by=defaultdict(dict)
    for r in read_jsonl(qa):
        if r['split']!='development_test' or not r.get('eligible') or r['ancestor_id'] in used: continue
        roles=by[r['ancestor_id']]
        if r['archive_role'] in roles: raise ValueError('repeated sample role')
        roles[r['archive_role']]=r
    keys=sorted((k for k,rows in by.items() if set(rows)==set(ROLES)), key=lambda k:hashlib.sha256(f"{c['salt']}:{k}".encode()).digest())
    if len(keys)!=940: raise ValueError(f'Expected 940 eligible independent groups, got {len(keys)}')
    n=c['ancestors']; items=[by[k][r] for k in keys[:n] for r in ROLES]
    args.output.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=c['workers']) as pool, (args.output/'detail.jsonl').open('x') as stream:
        results=[]
        for i,row in enumerate(pool.map(lambda r:process(r,c),items),1):
            stream.write(json.dumps(row,allow_nan=False)+'\n'); results.append(row)
            if i%30==0: print(f'{i}/{len(items)} clips',flush=True)
    write_json(args.output/'summary.json',dict(code_commit=args.commit,config_sha256=file_hash(args.config),elapsed_seconds=perf_counter()-start,
        ancestors_excluded=len(used),cohort_digest=hashlib.sha256('\n'.join(keys[:n]).encode()).hexdigest(),
        details_sha256=file_hash(args.output/'detail.jsonl'),**summarize(results,n,c)))


if __name__=='__main__': main()
