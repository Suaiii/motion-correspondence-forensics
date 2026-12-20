"""Re-derive locked dev996 global rows. Read only the registered cache/qualification and colliding files."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from core import PROJECT, ROOT, CACHE, HELPER, SUMMARY, ROLES, read, report, require, sha


def layout(rows, ids, n):
    roles=defaultdict(list)
    for i in ids: roles[rows[i]['ancestor_id']].append(rows[i]['archive_role'])
    require(len(roles)==n and all(sorted(x)==sorted(ROLES) for x in roles.values()),'Invalid paired split layout')


def clusters(keys):
    d=defaultdict(list)
    for i,k in enumerate(keys): d[k].append(i)
    return {tuple(x) for x in d.values() if len(x)>1}


def locked(c):
    d=PROJECT/c['cohort']['run']; j=d/'result.json'; ix=d/'dev_indices.npy'
    require(sha(j)==c['cohort_result_sha256'] and sha(ix)==c['index_file_sha256'] and sha(HELPER)==c['helper_sha256'], 'Control files or shared helper identity changed')
    v=read(j); a=v['audit']; require(v['commit']==c['control_result_commit'] and a['groups']==[399,400,996] and a['index_file_sha256']==c['index_file_sha256'], 'Control identity')
    selected=np.load(ix,allow_pickle=False)
    require(selected.shape==(2988,) and selected.dtype==np.dtype('<i8') and hashlib.sha256(selected.tobytes()).hexdigest()==c['cohort']['dev_indices_le_i64'] and np.all(np.diff(selected)>0),'Frozen global rows disagree')
    return selected


def run(config, out):
    begin=time.monotonic(); c=read(config); torch.set_num_threads(2)
    pinned=locked(c); require(sha(CACHE)==c['views']['exact']['sha256'] and sha(SUMMARY)==c['cohort']['summary_sha256'],'Frozen input differs')
    data=torch.load(CACHE,weights_only=True,map_location='cpu',mmap=True); rows=data['rows']; manifest=CACHE.with_name('qualification.jsonl'); require(sha(manifest)==c['cohort']['qualification'],'Qualification identity')
    with manifest.open() as f: eligible=[r for r in map(json.loads,f) if r['eligible']]
    byid={r['sample_id']:r for r in eligible}; require(len(byid)==len(eligible)==len(rows)==len({r['sample_id'] for r in rows})==4597,'Qualification sample identity')
    split=defaultdict(list); ancestors=defaultdict(set)
    for i,r in enumerate(rows):
        require(all(byid[r['sample_id']][k]==v for k,v in r.items()) and r['label']==int(r['archive_role']!='real'),f'Cache join/label mismatch at {i}')
        split[r['split']].append(i);ancestors[r['ancestor_id']].add(r['split'])
    require(all(len(v)==1 for v in ancestors.values()),'Cross-split ancestor')
    train,cal,dev=(split[k] for k in ('train','calibration','development_test'));layout(rows,train,399);layout(rows,dev,1000)
    require(len(cal)==len({rows[i]['ancestor_id'] for i in cal})==400 and all(rows[i]['archive_role']=='real' for i in cal),'Calibration split mismatch')
    files=clusters(r['expected_sha256'] for r in rows); frames=clusters(tuple(r['dense_decoded_sha256']) for r in rows); residual=clusters(hashlib.sha256(x.numpy().tobytes()).digest() for x in data['residual']);
    require(files==frames==residual,'Byte, decoded-frame and cached tensor duplicate sets differ')
    cross=[g for g in files if len({rows[i]['split'] for i in g})>1]; blocked=set(); verified=0; pairs=0
    for g in cross:
        require({rows[i]['split'] for i in g}=={'train','development_test'} and len({rows[i]['archive_role'] for i in g})==1,'New cross-split collision')
        for i in g:
            r=rows[i]; require(sha(PROJECT/Path(r['path']))==r['expected_sha256'],'Source-file byte mismatch');verified+=1
            if r['split']=='development_test':
                blocked.add(r['ancestor_id'])
                for k in g:
                    if rows[k]['split']=='train': require(torch.equal(data['residual'][i],data['residual'][k]),'Cross-split residual mismatch');pairs+=1
    kept=np.array([i for i in dev if rows[i]['ancestor_id'] not in blocked],dtype='<i8');layout(rows,kept,996)
    excluded=[i for i in dev if rows[i]['ancestor_id'] in blocked]; require(excluded==c['cohort']['exclude_cache_rows'] and np.array_equal(kept,pinned),'Independently rebuilt rows differ')
    remain=[tuple(i for i in g if i not in excluded) for g in files]; remain=[g for g in remain if len(g)>1]
    require((len(cross),len(blocked),verified,pairs,len(remain))==(4,4,12,9,2) and all(all(rows[i]['split']=='train' for i in g) for g in remain),'Unexpected surviving duplicate')
    result=dict(config_sha256=sha(config),result_sha256=c['cohort_result_sha256'],index_file_sha256=c['index_file_sha256'],indices_le_i64=hashlib.sha256(kept.tobytes()).hexdigest(),excluded_cache_rows=excluded,cache_rows=len(rows),train_groups=399,cal_real=400,dev_groups=996,rehashed_source_files=verified,cross_residual_pairs=pairs,retained_train_dup_groups=2,remaining_exact_cross_groups=0,near_duplicates_exhaustively_excluded=False,cpu_seconds=time.monotonic()-begin)
    report(out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.config,a.out)
