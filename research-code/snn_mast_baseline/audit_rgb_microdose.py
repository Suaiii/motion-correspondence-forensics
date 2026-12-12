"""Frozen same-RGB microdose assay with matched-head and threshold instrumentation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import interpolate

from audit_r016_cache_alignment import role
from cache_native_pairs import normalize_pixels
from e2_phase import load_models, reextract
from features import archive_compatible_rgb, encode, load_backbone
from p08_followup import inputs, write_json
from run import digest
from summarize_r016_cache_fix import frozen_cut

ROLES=('real','HunyuanVideo','Wan2.1')
HEADS=('i1d1','i1d0')


def selected(rows, cfg, stage):
    groups=defaultdict(dict)
    for i,r in enumerate(rows):
        if r['split']!='development_test': continue
        key=r['ancestor_id']; name=role(r)
        if name in groups[key]: raise ValueError('Duplicate material role')
        groups[key][name]=(i,r)
    excluded=[]
    for entry in cfg['exposed']:
        p=Path(entry['path'])
        if digest(p)!=entry['sha256']: raise ValueError('Exclusion receipt changed')
        excluded.append({json.loads(l)['ancestor_id'] for l in p.read_text().splitlines()})
    if any(len(s)!=60 for s in excluded) or excluded[0]&excluded[1]: raise ValueError('Unexpected exposed cohorts')
    additional=set()
    for entry in cfg.get('engineering_exclusions',[]):
        p=Path(entry['path'])
        if digest(p)!=entry['sha256']: raise ValueError('Engineering exclusion receipt changed')
        drop={r['ancestor_id'] for r in json.loads(p.read_text())['rows']}
        if len(drop)!=entry['expected_groups'] or drop&additional or any(drop&s for s in excluded):
            raise ValueError('Unexpected engineering exclusion cohort')
        additional.update(drop)
    pool=excluded[0] if stage=='pilot' else set(groups).difference(*excluded,additional)
    if len(pool)!=(60 if stage=='pilot' else 880-len(additional)): raise ValueError('Unexpected candidate cohort')
    ordered=sorted(pool,key=lambda x:hashlib.sha256(f"{cfg['selection_salts'][stage]}:{x}".encode()).digest())
    n=cfg['ancestors'][stage]; chosen=ordered[:n]
    if len(chosen)!=n or any(set(groups[k])!=set(ROLES) for k in chosen): raise ValueError('Invalid cohort')
    return [[groups[k][r] for r in ROLES] for k in chosen]


def resize_raw(pixels):
    t=torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).float().div_(255)
    return interpolate(t,(224,224),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)


def bounded_noise(clean, rng, doses, cap_multiple):
    """Match dose without asymmetric clipping: random paired +/- moves share headroom."""
    flat=clean.contiguous().flatten()
    room=torch.minimum(flat,1-flat)
    keep=torch.nonzero(room>0,as_tuple=True)[0]
    keep=keep[torch.randperm(len(keep),generator=rng)]
    keep=keep[:len(keep)//2*2].reshape(-1,2)
    x,y=keep[:,0],keep[:,1]
    room=torch.minimum(room[x],room[y])
    g=torch.randn(len(x),generator=rng); shape=g.abs()
    direction=g.sign()
    views={}
    for dose in doses:
        target=dose/255
        cap=room.clamp_max(target*cap_multiple)
        needed=target*len(flat)/2
        feasible=len(cap)>0 and cap.sum().item()>=needed
        if feasible:
            lo=0.; hi=1.
            while torch.minimum(shape*hi,cap).sum().item()<needed:
                hi*=2
                if hi>1e8: raise RuntimeError('Could not bracket bounded noise dose')
            for _ in range(22):
                mid=(lo+hi)/2
                if torch.minimum(shape*mid,cap).sum().item()<needed: lo=mid
                else: hi=mid
            moves=torch.minimum(shape*((lo+hi)/2),cap)*direction
            t=flat.clone(); t[x]+=moves; t[y]-=moves
            if t.min()<0 or t.max()>1: raise RuntimeError('Bounded noise exceeded channel range')
            t=t.reshape_as(clean)
        else:
            t=clean
        a=t-clean
        views[dose]=(t,a.abs().mean().item()*255,a.mean().item()*255,feasible)
    return views


def build_views(row, cfg):
    raw=[]
    def once(pixels):
        x=resize_raw(pixels); raw.append(x)
        return normalize_pixels(pixels) if len(raw)==1 else x
    _, views=reextract(row,[Fraction(0),Fraction(cfg['phase_direction_seconds'])],1.,normalizer=once)
    if len(raw)!=2: raise RuntimeError('Expected two raw phases and exactly one encode')
    clean=views[0]; directional=(raw[1]-raw[0]).contiguous()
    key=hashlib.sha256(f"{cfg['noise_seed']}:{row['sample_id']}".encode()).digest()
    rng=torch.Generator().manual_seed(int.from_bytes(key[:8],'big'))
    random=torch.randn(clean.shape,generator=rng); random-=random.mean()
    options={'zero':clean}; audit={}
    bounded=cfg.get('noise_protocol')=='headroom_antithetic'
    directions=(('phase',directional),) if bounded else (('phase',directional),('noise',random))
    for name,direction in directions:
        available=direction.abs().mean().item()*255
        direction=direction/direction.abs().mean().clamp_min(1e-12)
        shape=direction.clamp(-cfg['direction_clip'],cfg['direction_clip'])
        shape=shape/shape.abs().mean().clamp_min(1e-12)
        for dose in cfg['dose_levels']:
            label=f'{name}_{dose:g}'; trial=(clean+shape*(dose/255)).clamp(0,1)
            actual=(trial-clean).abs().mean().item()*255
            okay=(name!='phase' or available>=dose) and abs(actual/dose-1)<=cfg['dose_relative_tolerance']
            # Clip remains in request denominator; never rescale a failed dose.
            options[label]=trial if okay else clean
            audit[label]=dict(dose=actual,source_direction_mae=available,eligible=okay,
                insufficient_direction=name=='phase' and available<dose, outside_tolerance=abs(actual/dose-1)>cfg['dose_relative_tolerance'])
    if bounded:
        paired_rng=torch.Generator().manual_seed(int.from_bytes(key[:8],'big'))
        for dose,(trial,actual,mean,feasible) in bounded_noise(clean,paired_rng,cfg['dose_levels'],cfg['direction_clip']).items():
            label=f'noise_{dose:g}'; within=abs(actual/dose-1)<=cfg['dose_relative_tolerance']
            okay=feasible and within and abs(mean)<=1e-5
            options[label]=trial if okay else clean
            audit[label]=dict(dose=actual,source_direction_mae=None,eligible=okay,signed_mean=mean,
                insufficient_direction=False,outside_tolerance=not within,insufficient_symmetric_headroom=not feasible)
    return options,audit


def rms(t): return t.square().flatten(1).mean(1).sqrt()


def forward_trace(model, x, baseline=None, near=.02):
    trace={}; calls=0; original=model.activate
    def activate(v):
        nonlocal calls
        out=original(v)
        if calls<8:
            trace[f'v{calls}']=v
            trace[f's{calls}']=out
        calls+=1
        return out
    def hook(k):
        def record(_m,_x,y): trace[k]=y[0] if isinstance(y,tuple) else y
        return record
    stages={'projected':model.channel_norm,'fusion':model.fusion,**{f'block{i+1}':b for i,b in enumerate(model.blocks)}}
    hooks=[module.register_forward_hook(hook(k)) for k,module in stages.items()]
    try:
        with patch.object(model,'activate',activate):
            temporal,_=model.temporal_features(x); trace['readout']=temporal
            logits=model.auxiliary_head(temporal).flatten()
    finally:
        for h in hooks: h.remove()
    if calls!=56: raise RuntimeError(f'Unexpected number of traced activations: {calls}')
    if baseline is None: return logits,trace
    n=len(x); result={}
    for k in [*stages,'readout']:
        before=baseline[k].reshape(n,-1); after=trace[k].reshape(n,-1)
        result[k]=(rms(after-before)/(rms(before)+1e-8)).cpu().numpy()
    vb=torch.stack([baseline[f'v{i}'] for i in range(8)],dim=1).flatten(1)
    va=torch.stack([trace[f'v{i}'] for i in range(8)],dim=1).flatten(1)
    dist=(vb - (vb.floor().clamp(0,3)+.5)).abs()
    close=dist<=near
    cross=(vb.add(.5).floor().clamp(0,4)!=va.add(.5).floor().clamp(0,4))
    result.update(margin_mean=dist.mean(1).cpu().numpy(), near_fraction=close.float().mean(1).cpu().numpy(),
        cross_fraction=cross.float().mean(1).cpu().numpy(),cross_near=((cross&close).sum(1)/close.sum(1).clamp_min(1)).cpu().numpy(),
        cross_far=((cross&~close).sum(1)/(~close).sum(1).clamp_min(1)).cpu().numpy(),
        potential_delta=rms(va-vb).cpu().numpy())
    if model.discrete:
        physical=(torch.stack([baseline[f's{i}'] for i in range(8)],1)!=torch.stack([trace[f's{i}'] for i in range(8)],1)).flatten(1)
        if not torch.equal(cross,physical): raise RuntimeError('Tracked threshold disagree with discrete forward')
    return logits,result


def phase_zero_check(logits, archives, models, rows, indices, cfg):
    finding={}
    for seed,heads in models.items():
        finding[str(seed)]={}
        for arm in HEADS:
            _,cal,old,dev,_=heads[arm]
            j=np.searchsorted(dev,indices)
            if not np.array_equal(dev[j],indices): raise ValueError('split leakage')
            expected=old[j]; got=logits[str(seed)][arm]['zero']
            if not np.isfinite(got).all(): raise ValueError('nonfinite baseline')
            archives[str(seed)][arm]=dict(clean_archive=expected.tolist(),cal_iqr=float(np.quantile(cal,.75)-np.quantile(cal,.25)),
                cuts={str(a):float(frozen_cut(cal,a)) for a in (.05,.01)})
            finding[str(seed)][arm]=dict(max=float(abs(expected-got).max()),
                flips={str(a):int(((expected>frozen_cut(cal,a))!=(got>frozen_cut(cal,a))).sum()) for a in (.05,.01)})
    passed=all(r['max']<=cfg['zero_tolerance'] and not any(r['flips'].values()) for v in finding.values() for r in v.values())
    return dict(passed=passed,checks=finding)


@torch.inference_mode()
def score(models, features, near, trace_enabled):
    scores={}; traces={}; n=len(features['zero']); batch=8
    for seed,arms in models.items():
        scores[str(seed)]={}; traces[str(seed)]={}
        for arm in HEADS:
            model=arms[arm][0]; preds=defaultdict(list); observed=defaultdict(lambda:defaultdict(list))
            for start in range(0,n,batch):
                k=min(n-start,batch)
                def pack(x):
                    a=x[start:start+k]
                    return (a if k==batch else torch.cat([a,a[-1:].expand(batch-k,*a.shape[1:])])).cuda()
                if trace_enabled:
                    y,base=forward_trace(model,pack(features['zero'])); preds['zero'].extend(y[:k].cpu().tolist())
                for label,x in features.items():
                    if trace_enabled and label=='zero': continue
                    if trace_enabled:
                        y,measurement=forward_trace(model,pack(x),base,near)
                        for name,v in measurement.items(): observed[label][name].extend(v[:k].tolist())
                    else:
                        temporal,_=model.temporal_features(pack(x)); y=model.auxiliary_head(temporal).flatten()
                    preds[label].extend(y[:k].cpu().tolist())
                if trace_enabled: del base
            scores[str(seed)][arm]={k:np.array(v) for k,v in preds.items()}; traces[str(seed)][arm]=observed
    return scores,traces


def diagnose_delivery(a,cfg):
    manifest=Path(cfg['qualification_manifest'])
    if digest(manifest)!=cfg['qualification_sha256']: raise ValueError('Qualification source changed')
    rows=[r for line in manifest.read_text().splitlines() if (r:=json.loads(line)).get('eligible')]
    torch.set_num_threads(2)
    groups=selected(rows,cfg,'pilot'); flat=[r for group in groups for _,r in group]; failed=defaultdict(lambda:defaultdict(Counter))
    a.output.mkdir(parents=True,exist_ok=False)
    with ThreadPoolExecutor(max_workers=3) as pool, (a.output/'delivery_detail.jsonl').open('x') as f:
        for row,audit in zip(flat,pool.map(lambda r:build_views(r,cfg)[1],flat),strict=True):
            name=role(row)
            for label,d in audit.items():
                count=failed[label][name]
                for field in ('eligible','insufficient_direction','outside_tolerance'):
                    count[field]+=int(d[field])
            f.write(json.dumps(dict(asset=row['sample_id'],role=name,detail=audit),allow_nan=False)+'\n')
    write_json(a.output/'summary.json',dict(stage='diagnostic',code_commit=a.commit,config_sha256=digest(a.config),
        records=len(flat),by_role=failed,detail_sha256=digest(a.output/'delivery_detail.jsonl')))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); p.add_argument('stage',choices=('pilot','holdout','diagnostic')); a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    if a.stage=='diagnostic': return diagnose_delivery(a,cfg)
    ep=a.config.with_name(cfg['e2_config']); e2=json.loads(ep.read_text()); t=perf_counter()
    if digest(ep)!=cfg['e2_config_sha256']: raise ValueError('Unexpected archive settings')
    if a.stage=='holdout':
        pilot=json.loads(Path(cfg['pilot_receipt']).read_text())
        if not pilot['zero_phase']['passed'] or pilot['config_sha256']!=digest(a.config) or not pilot['delivery']['checks_pass']:
            raise ValueError('No matching completed pilot, or RGB/features did not qualify')
    torch.manual_seed(cfg['noise_seed']); torch.set_num_threads(2); torch.set_float32_matmul_precision('highest'); torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=False
    with Path(e2['gpu_lock']).open('r+') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); cache,prior=inputs(e2); del prior
        heads=load_models(e2,cache); model_path=Path(e2['xclip'])
        if digest(model_path/'model.safetensors')!=e2['xclip_sha256']: raise ValueError('Unexpected X-CLIP weights')
        backbone=load_backbone(model_path,'cuda'); cohort=selected(cache['rows'],cfg,a.stage)
        a.output.mkdir(parents=True,exist_ok=False); indices=[]; rows=[]; features=defaultdict(list); delivery=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i,triplet in enumerate(cohort,1):
                batch=list(pool.map(lambda x:build_views(x[1],cfg),triplet)); labels=batch[0][0].keys()
                indices.extend(x[0] for x in triplet); rows.extend(x[1] for x in triplet); delivery.extend(x[1] for x in batch)
                for label in labels:
                    packed=archive_compatible_rgb(torch.stack([v for x,_ in batch for v in (x['zero'],x[label])])).cuda()
                    output=encode(backbone,packed)['residual'].cpu()
                    features[label].append(output[1::2].contiguous())
                if i%6==0: print(f'{i}/{len(cohort)} groups',flush=True)
        x={k:torch.cat(v) for k,v in features.items()}; clean=x['zero']; del backbone,features
        archive=defaultdict(dict); baseline,_=score(heads,{'zero':clean},cfg['near_threshold'],False)
        zero=phase_zero_check(baseline,archive,heads,rows,indices,cfg)
        meta=dict(stage=a.stage,code_commit=a.commit,config_sha256=digest(a.config),ancestors=len(cohort),zero_phase=zero)
        if not zero['passed']:
            write_json(a.output/'summary.json',meta); raise RuntimeError('Zero-dose archive check failed; no interpretation')
        delivered={}
        for label,u in x.items():
            if label=='zero': continue
            d=(u-clean).abs(); mask=np.array([t[label]['eligible'] for t in delivery]);
            for i,ds in enumerate(d):
                delivery[i][label].update(feature_mae=[ds[:,:5].mean().item(),ds[:,5:].mean().item(),ds.mean().item()])
            if any(mask & (d.flatten(1).amax(1).numpy()==0)): raise RuntimeError('Nonzero accepted perturbation did not reach head')
            delivered[label]={r:sum(bool(m) and role(row)==r for m,row in zip(mask,rows)) for r in ROLES}
        okay=all(n>=cfg['minimum_role_valid_fraction']*len(cohort) for m in delivered.values() for n in m.values())
        meta['delivery']=dict(valid_by_role=delivered,checks_pass=okay)
        if not okay:
            write_json(a.output/'delivery_detail.json',dict(rows=rows,measurements=delivery));
            write_json(a.output/'summary.json',meta); raise RuntimeError(f'{a.stage} did not meet registered dose cover')
        scores,trace=score(heads,x,cfg['near_threshold'],True)
        if any(not np.array_equal(s['zero'],baseline[k][arm]['zero']) for k,v in scores.items() for arm,s in v.items()):
            raise RuntimeError('Trace changed zero-dose score')
        for k,v in scores.items():
            for arm,s in v.items():
                if not all(np.isfinite(z).all() for z in s.values()): raise RuntimeError('Nonfinite perturbed score')
        result=dict(**meta,elapsed_seconds=perf_counter()-t,layout='fp32_channels_last_matmul_highest_cudnn_tf32_on',
            rows=[{k:r[k] for k in ('sample_id','ancestor_id','label')}|{'role':role(r)} for r in rows],delivery_detail=delivery,
            scores={k:{a:{v:z.tolist() for v,z in s.items()} for a,s in h.items()} for k,h in scores.items()},archive=archive,trace=trace)
        detail=a.output/'detail.json'; write_json(detail,result)
        write_json(a.output/'summary.json',dict(**meta,detail_sha256=digest(detail),elapsed_seconds=result['elapsed_seconds']))


if __name__=='__main__': main()
