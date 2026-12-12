"""Lock disjoint development cohorts and cache the frozen v3 perturbation features."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path

import torch

from audit_rgb_microdose import ROLES, build_views, selected
from audit_r016_cache_alignment import role
from features import archive_compatible_rgb, encode, load_backbone
from p08_followup import inputs
from p08_overnight import atomic, now, read, report
from run import digest


def setup(config):
    plan=read(config); vp=config.with_name(plan['v3_config']); v3=read(vp)
    ep=vp.with_name(v3['e2_config'])
    if digest(vp)!=plan['v3_config_sha256'] or digest(ep)!=v3['e2_config_sha256']:
        raise ValueError('Frozen assay config changed')
    return plan,v3,read(ep)


def archived(plan,name):
    spec=plan[name]; path=Path(spec['path'])
    if digest(path)!=spec['sha256']:
        raise ValueError(f'{name} archive changed')
    return read(path)


def lock_groups(exact,plan,v3,out,key):
    rows=exact['rows']; by=defaultdict(dict)
    for i,r in enumerate(rows):
        if r['split']=='development_test':
            by[r['ancestor_id']][role(r)]=i
    if len(by)!=1000 or any(set(v)!=set(ROLES) for v in by.values()):
        raise ValueError('Development cohort is not 1,000 complete triplets')
    forbidden={}
    for k,entry in enumerate(v3['exposed']):
        p=Path(entry['path'])
        if digest(p)!=entry['sha256']:
            raise ValueError('E2 exclusion hash mismatch')
        forbidden[f'E2_{k}']={r['ancestor_id'] for r in map(__import__('json').loads,p.read_text().splitlines())}
    for k,entry in enumerate(v3['engineering_exclusions']):
        p=Path(entry['path'])
        if digest(p)!=entry['sha256']:
            raise ValueError('v2 exclusion hash mismatch')
        forbidden[f'engineering_{k}']={r['ancestor_id'] for r in read(p)['rows']}
    for k,stage in [('old_pilot','pilot'),('old_holdout','holdout')]:
        old=archived(plan,k)['rows']
        regen=[r for group in selected(rows,v3,stage) for _,r in group]
        if [(r['sample_id'],r['ancestor_id'],r['label'],r['role']) for r in old]!=[
                (r['sample_id'],r['ancestor_id'],r['label'],role(r)) for r in regen]:
            raise ValueError(f'{k} archive does not reproduce')
        forbidden[k]={r['ancestor_id'] for r in old}
    for name,spec in plan.get('additional_exposed',{}).items():
        forbidden[name]={r['ancestor_id'] for r in archived({name:spec},name)['rows']}
    union=set().union(*forbidden.values())
    if not union<=by.keys():
        raise ValueError('Exposed list outside development')
    pool=set(by)-union
    cohorts={k:[by[r['ancestor_id']][r['role']] for r in archived(plan,k)['rows']]
             for k in ('old_pilot','old_holdout')}
    for name,spec in plan['cohorts'].items():
        keys=sorted(pool,key=lambda g:(hashlib.sha256(f"{spec['salt']}:{g}".encode()).digest(),g))[:spec['groups']]
        if len(keys)!=spec['groups']:
            raise ValueError(f'Insufficient independent triplets for {name}')
        cohorts[name]=[by[g][r] for g in keys for r in ROLES]
        pool.difference_update(keys)
    manifest=out/'cohorts.json'
    report(manifest,dict(**key,cohorts=cohorts))
    ids={name:hashlib.sha256(('\n'.join(rows[i]['sample_id'] for i in ids)+'\n').encode()).hexdigest()
         for name,ids in cohorts.items()}
    report(out/'cohorts_receipt.json',dict(**key,created_at=now(),config_selection=plan['cohorts'],
           pool_before_independent=1000-len(union),unassigned=len(pool),exclusion_union=len(union),
           exclusions={k:len(v) for k,v in forbidden.items()},overlap_old_pilot_with_e2=len(forbidden['old_pilot']&forbidden['E2_0']),
           ordered_sample_id_sha256=ids,cohorts_sha256=digest(manifest)))


@torch.inference_mode()
def extract(exact,plan,v3,e2,out,key,name):
    target=out/name; target.mkdir(exist_ok=True)
    receipt=read(out/'cohorts_receipt.json'); manifest=out/'cohorts.json'
    if digest(manifest)!=receipt['cohorts_sha256'] or any(receipt[k]!=v for k,v in key.items()):
        raise ValueError('Frozen cohort receipt mismatch')
    ids=read(manifest)['cohorts'][name]; rows=[exact['rows'][i] for i in ids]
    if any(r['split']!='development_test' for r in rows):
        raise ValueError('Cohort outside development')
    finished=target/'features_receipt.json'
    if finished.exists():
        obj=read(finished)
        if any(obj[k]!=v for k,v in key.items()) or obj['cohorts_sha256']!=digest(manifest):
            raise ValueError('Feature provenance mismatch')
        if obj['artifact_sha256']!=digest(target/'features.pt'):
            raise ValueError('Feature digest mismatch')
        return obj
    model_path=Path(e2['xclip'])
    if digest(model_path/'model.safetensors')!=e2['xclip_sha256']:
        raise ValueError('Frozen X-CLIP weights changed')
    backbone=load_backbone(model_path,'cuda')
    v3=dict(v3,dose_levels=[.125]); views=('zero','phase_0.125','noise_0.125')
    valid={v:Counter() for v in views[1:]}
    entries=defaultdict(list); delivery=[]; maxdiff=0.; disqualified=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pos in range(0,len(ids),3):
            triplet=rows[pos:pos+3]; indices=ids[pos:pos+3]
            batch=list(pool.map(lambda r:build_views(r,v3),triplet))
            chunk={}
            for mode in views:
                packed=archive_compatible_rgb(torch.stack([view for x,_ in batch for view in (x['zero'],x[mode])])).cuda()
                chunk[mode]=encode(backbone,packed)['residual'].cpu()[1::2].contiguous()
                if not chunk[mode].isfinite().all():
                    raise FloatingPointError('Nonfinite extracted feature')
            reference=exact['residual'][indices]
            maxdiff=max(maxdiff,(reference-chunk['zero']).abs().max().item())
            if maxdiff>plan['zero_feature_atol']:
                raise ValueError(f'Zero dose differs from exact cache: {maxdiff}')
            for j,(r,(_,audit)) in enumerate(zip(triplet,batch,strict=True)):
                for mode in views[1:]:
                    okay=audit[mode]['eligible']; valid[mode][role(r)]+=int(okay)
                    diff=(chunk[mode][j]-chunk['zero'][j]).abs()
                    audit[mode]['feature_mae']=[diff[:,:5].mean().item(),diff[:,5:].mean().item(),diff.mean().item()]
                    if okay and diff.max().item()==0:
                        disqualified.append(dict(pos=pos+j,view=mode,reason='eligible perturbation did not reach features'))
                    if not okay and diff.max().item()!=0:
                        raise ValueError('Dose fallback differs from zero')
                delivery.append(audit)
            for mode,val in chunk.items(): entries[mode].append(val)
            if pos%18==0: print(name,(pos+3)//3,'/',len(ids)//3,flush=True)
    passed=not disqualified and all(valid[v][g]>=v3['minimum_role_valid_fraction']*len(ids)/3 for v in views[1:] for g in ROLES)
    artifact=target/'features.pt'
    atomic(artifact,lambda f:torch.save(dict(indices=ids,features={k:torch.cat(v) for k,v in entries.items()}),f))
    report(target/'delivery.json',dict(delivery=delivery,unexpected=disqualified))
    obj=dict(**key,group=name,n=len(ids)//3,cohorts_sha256=digest(manifest),artifact_sha256=digest(artifact),
             delivery_sha256=digest(target/'delivery.json'),valid_by_role=valid,zero_feature_max=maxdiff,
             dose_admission=passed,created_at=now())
    report(finished,obj)
    return obj


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('lock','extract'))
    p.add_argument('config',type=Path);p.add_argument('commit');p.add_argument('--cohorts',nargs='+')
    a=p.parse_args(); plan,v3,e2=setup(a.config);out=Path(plan['output']);out.mkdir(parents=True,exist_ok=True)
    key=dict(code_commit=a.commit,config_sha256=digest(a.config),cache_sha256=e2['views']['exact']['sha256'])
    torch.set_num_threads(2); exact, prior=inputs(e2);del prior
    if a.mode=='lock':
        if (out/'cohorts.json').exists():
            r=read(out/'cohorts_receipt.json')
            if any(r[k]!=v for k,v in key.items()) or r['cohorts_sha256']!=digest(out/'cohorts.json'):
                raise ValueError('Existing lock differs')
            return
        lock_groups(exact,plan,v3,out,key);return
    if not a.cohorts or set(a.cohorts)-{'old_pilot','old_holdout',*plan['cohorts']}:
        p.error('Unknown or missing extraction cohort')
    torch.manual_seed(v3['noise_seed']);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=False
    with Path(e2['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in a.cohorts:
            print(extract(exact,plan,v3,e2,out,key,name),flush=True)


if __name__=='__main__': main()
