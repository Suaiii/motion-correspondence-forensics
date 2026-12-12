"""Frozen same-video phase intervention and explicit support gate for E2."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter

import av
import numpy as np
import torch

from audit_r016_cache_alignment import role, order_digest
from cache_native_pairs import normalize_pixels
from features import archive_compatible_rgb, encode, load_backbone
from p08_followup import identity, inputs, write_json
from run import digest
from train_temporal import make_scoring_model, statistic_features


ARMS = ('statistics', 'semantic', 'i1d1', 'i1d0')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')


def rgb(frame, *, native_trace=None, timestamp=None):
    image = frame.to_ndarray(format='rgb24')
    if native_trace is not None:
        native_trace(timestamp, image)
    h, w = image.shape[:2]
    edge = min(h, w)
    top, left = (h-edge)//2, (w-edge)//2
    return image[top:top+edge, left:left+edge]


def pairs(frames):
    x = frames.astype(np.float32)
    return np.abs(x[1:]-x[:-1]).mean(axis=(1,2,3))


def reextract(row, offsets, epsilon, *, native_trace=None, grid_trace=None, normalizer=normalize_pixels):
    started = perf_counter()
    path = Path(row['path'])
    if digest(path) != row['expected_sha256']:
        raise RuntimeError('original media hash mismatch')
    frames, pts = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        media = dict(fps=str(stream.average_rate), time_base=str(stream.time_base),
                     codec=stream.codec_context.name, width=stream.width, height=stream.height)
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('missing PTS')
            time = frame.pts * frame.time_base
            if pts and time <= pts[-1]:
                raise ValueError('non-increasing PTS')
            frames.append(rgb(frame, native_trace=native_trace, timestamp=time)); pts.append(time)
            if time - pts[0] >= offsets[-1] + Fraction(7,8):
                break
    if len(pts)<2 or pts[-1]-pts[0] < offsets[-1]+Fraction(7,8):
        raise ValueError('incomplete shared interval')
    native_sha = [hashlib.sha256(frame.tobytes()).hexdigest() for frame in frames]
    info, normalized = [], []
    for offset in offsets:
        pixels, brackets, weights = [], [], []
        for j in range(8):
            target = pts[0]+offset+Fraction(j,8)
            hi = bisect_left(pts,target)
            lo = hi if pts[hi]==target else hi-1
            weight = Fraction(0) if hi==lo else (target-pts[lo])/(pts[hi]-pts[lo])
            if frames[lo].shape != frames[hi].shape:
                raise ValueError('bracket geometry changed')
            pixels.append(frames[hi] if hi==lo else np.rint(frames[lo]*(1-float(weight))+frames[hi]*float(weight)).astype(np.uint8))
            brackets.append([lo,hi]); weights.append(weight)
        array=np.stack(pixels)
        if grid_trace is not None:
            grid_trace(offset, array)
        processed=normalizer(pixels)
        final=processed.permute(0,2,3,1).mul(255).round().byte().numpy()
        info.append(dict(offset=str(offset), brackets=brackets, weights=list(map(str,weights)),
                         lag_seconds=[float(offset+Fraction(j,8)-(pts[lo]-pts[0])) for j,(lo,hi) in enumerate(brackets)],
                         bracket_seconds=[float(pts[hi]-pts[lo]) for lo,hi in brackets],
                         pre_near_repeat=int((pairs(array)<=epsilon).sum()),
                         pre_exact_repeat=int((pairs(array)==0).sum()),
                         post_near_repeat=int((pairs(final)<=epsilon).sum()),
                         post_exact_repeat=int((pairs(final)==0).sum())))
        normalized.append(processed)
    delta=(normalized[1]-normalized[0]).abs().mean(dim=(1,2,3)).mul(255)
    details=dict(**media, pts_seconds=list(map(str,pts)), interval_seconds=float(pts[-1]-pts[0]),
                 native_exact_repeats=len(native_sha)-len(set(native_sha)),
                 native_near_repeats=int(sum(np.abs(a.astype(np.float32)-b).mean()<=epsilon for a,b in zip(frames,frames[1:]))),
                 phases=info, mean_shift_mae=delta.mean().item(), frame_shift_mae=delta.tolist(),
                 seconds=perf_counter()-started)
    return details, torch.stack(normalized)


def load_models(cfg, data):
    run=Path(cfg['frozen_run'])
    summary=run/'final_summary.json'
    if digest(summary)!=cfg['frozen_summary_sha256']:
        raise ValueError('unexpected P0.8 final summary hash')
    history=json.loads(summary.read_text())
    specs={}
    for seed in cfg['seeds']:
        specs[seed]={}
        for arm in ARMS:
            archived=history['per_seed'][str(seed)][arm]['918']['receipt']
            p=run/'curves'/f'seed{seed}'/arm/'update918'
            receipt=json.loads((p/'receipt.json').read_text())
            if (receipt!=archived or digest(p/'checkpoint.pt')!=receipt['checkpoint_sha256'] or
                    digest(p/'scores.npz')!=receipt['scores_sha256'] or receipt['code_commit']!=cfg['frozen_commit']):
                raise ValueError(f'checkpoint provenance mismatch: {p}')
            checkpoint=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True)
            if (checkpoint['arm'],checkpoint['seed'],checkpoint['update'],checkpoint['cache_sha256'])!=(arm,seed,918,cfg['views']['exact']['sha256']):
                raise ValueError(f'checkpoint contract mismatch: {p}')
            model=make_scoring_model(arm,data,2.0).cuda().eval(); model.load_state_dict(checkpoint['model'])
            with np.load(p/'scores.npz') as scores:
                specs[seed][arm]=(model, scores['calibration'].astype(float), scores['exact'].copy(),
                                  scores['dev_indices'].copy(), receipt['checkpoint_sha256'])
    return specs


def choose(rows, config, stage):
    grouped=defaultdict(list)
    for row in rows:
        if row['split']=='development_test': grouped[row['ancestor_id']].append(row)
    order=sorted(grouped,key=lambda k:hashlib.sha256(f"{config['selection_seed']}:{k}".encode()).digest())
    if stage=='pilot': order=order[:config['pilot_ancestors']]
    return [[next(r for r in grouped[k] if role(r)==name) for name in ROLES] for k in order]


def gate(details,cfg):
    eligible=[r for r in details if 'error' not in r]
    by_role={g:[r for r in eligible if r['role']==g] for g in ROLES}
    dose=lambda r:r['mean_shift_mae']
    q={g:np.quantile([dose(r) for r in rows],[.1,.5,.9]).tolist() if rows else None for g,rows in by_role.items()}
    shared=None if any(x is None for x in q.values()) else [max(x[0] for x in q.values()),min(x[2] for x in q.values())]
    groups=defaultdict(list)
    for r in eligible: groups[r['ancestor_id']].append(r)
    allowed=lambda r: dose(r)>=cfg['min_shift_mae'] and all(p['post_exact_repeat']==0 for p in r['phases'])
    changed={g:sum(allowed(r) for r in rows) for g,rows in by_role.items()}
    supported=[a for a,rs in groups.items() if shared and len(rs)==3 and all(allowed(r) and shared[0]<=dose(r)<=shared[1] for r in rs)]
    # For attribution, require measured common support within each triplet and retain the all-ancestor analysis.
    all_n=len({r['ancestor_id'] for r in details})
    passed=(len(supported)>=cfg['minimum_support_fraction']*all_n and
            all(changed[g]>=cfg['minimum_perturbed_fraction']*all_n for g in ROLES))
    return dict(pass_support=bool(passed), requested_ancestors=all_n, physically_supported_triplets=len(supported),
                effective_by_role=changed, dose_quantiles=q, common_dose_range=shared,
                decoded_by_role={g:len(x) for g,x in by_role.items()}, failures=len(details)-len(eligible)), supported


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('output',type=Path)
    p.add_argument('stage',choices=('pilot','full')); p.add_argument('commit'); args=p.parse_args()
    start=perf_counter(); torch.set_num_threads(2); cfg=json.loads(args.config.read_text())
    if cfg.get('frozen_rgb_contract') != 'fp32_channels_last_archive' or cfg.get('zero_phase_tolerance') != 1e-5:
        raise ValueError('Missing registered archive-compatible RGB and zero-phase contract')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    if args.stage=='full' and not json.loads((args.output.parent/'pilot'/'summary.json').read_text())['gate']['pass_support']:
        raise ValueError('E2 pilot did not pass')
    if args.stage=='full' and not json.loads((args.output.parent/'pilot'/'summary.json').read_text())['zero_phase_check']['pass']:
        raise ValueError('E2 pilot did not match archived zero-phase scores')
    out=args.output; out.mkdir(parents=True,exist_ok=False)
    timer=perf_counter(); data, _=inputs(cfg); cache_seconds=perf_counter()-timer
    timer=perf_counter(); offsets=[Fraction(x) for x in cfg['phase_seconds']]; details=[]; data_parts=[]; index=[]
    selected=choose(data['rows'],cfg,args.stage)
    with Path(cfg['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pt=Path(cfg['xclip'])
        if digest(pt/'model.safetensors')!=cfg['xclip_sha256']: raise ValueError('wrong X-CLIP weights')
        models=load_models(cfg,data); backbone=load_backbone(pt,'cuda')
        load_seconds=perf_counter()-timer; feature_seconds=0.; decode_wall=0.
        def extract(row):
            metadata=dict(sample_id=row['sample_id'],ancestor_id=row['ancestor_id'],role=role(row))
            try:
                info,pixels=reextract(row,offsets,cfg['near_repeat_mae']); return {**metadata,**info},pixels
            except (ValueError,av.error.FFmpegError) as exc:
                return {**metadata,'error':str(exc)},None
        with ThreadPoolExecutor(max_workers=cfg['decode_workers']) as pool, (out/'timing.jsonl').open('x') as log:
            for k,triplet in enumerate(selected,1):
                timer=perf_counter(); batch=list(pool.map(extract,triplet)); decode_wall+=perf_counter()-timer
                for row,_ in batch:
                    details.append(row);log.write(json.dumps(row)+'\n')
                if all(frames is not None for _,frames in batch):
                    timer=perf_counter()
                    rgb_batch=archive_compatible_rgb(torch.cat([x for _,x in batch])).cuda()
                    if not rgb_batch.flatten(0,1).is_contiguous(memory_format=torch.channels_last):
                        raise RuntimeError('X-CLIP changed registered RGB storage layout')
                    encoded=encode(backbone,rgb_batch)
                    data_parts.append({k:x.cpu() for k,x in encoded.items()})
                    feature_seconds+=perf_counter()-timer
                    index.extend(row['sample_id'] for row in triplet)
                if k%25==0: print(f'{k}/{len(selected)} ancestors',flush=True)
        if not data_parts: raise ValueError('no complete triplets available for intervention')
        features={k:torch.cat([d[k] for d in data_parts]).unflatten(0,(-1,2)) for k in data_parts[0]}
        from e2_phase_score import evaluate
        torch.cuda.synchronize(); timer=perf_counter()
        support, supported=gate(details,cfg)
        result=evaluate(cfg,data,index,features,models,supported,out)
        torch.cuda.synchronize(); inference_seconds=perf_counter()-timer
        replay_max=max(gap for seed in result['baseline_replay_max_delta'].values() for gap in seed.values())
        zero_phase=dict(tolerance=cfg['zero_phase_tolerance'], observed_max=replay_max,
                        settings=dict(layout=cfg['frozen_rgb_contract'], matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                      cudnn_tf32=torch.backends.cudnn.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark))
        zero_phase['pass']=replay_max<=zero_phase['tolerance']
        timing=dict(cache_read=cache_seconds,weight_load=load_seconds,decode_and_normalize=decode_wall,
                    extract_features=feature_seconds,score_and_analysis=inference_seconds,
                    total=perf_counter()-start, training=None, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write_json(out/'summary.json',dict(stage=args.stage,code_commit=args.commit,config_sha256=digest(args.config),
                   parent_code=cfg['frozen_commit'],cache_order_sha256=order_digest(data['rows']),gate=support,
                   phases=cfg['phase_seconds'],timing=timing, zero_phase_check=zero_phase, **result))


if __name__=='__main__': main()
