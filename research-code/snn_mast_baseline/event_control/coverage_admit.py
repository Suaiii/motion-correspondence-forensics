"""Bind internal training candidates to 12/12 data, then screen against the event cohort."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import av
import cv2
import numpy as np
import torch

from bottleneck_refit import digest, require, SEALS
from coverage_train import save_json

NAMES = ['HunyuanVideo', 'Wan2.1']
SURVEY = {'pilot':'2df8da5582e8edaf68f167619cd0a8fc401cce834ec07ff6efa5a598fff55220',
          'full':'1efae58ec7d872a42146dfad77f4883cb9d9607a87230e42c9d38f31decd2ac6'}


def phash(image):
    z = cv2.dct(cv2.resize(image,(32,32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].copy().ravel()
    z[0] = 0
    return np.packbits(z > np.median(z[1:])).tobytes().hex()


def probe(row):
    cv2.setNumThreads(1)
    path = Path(row['path'])
    require(digest(path)==row['expected_sha256'], 'source media')
    rgb = []
    marks = {}
    stride = 1
    pts = row['dense_pts']
    ords = row['dense_ordinals']
    tb = Fraction(row['stream']['time_base'])
    require(len(set(ords))==8 and all((v-pts[0])*tb == Fraction(j,8) for j,v in enumerate(pts)), 'actual eight timestamps')
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        for i, frame in enumerate(clip.decode(stream)):
            if i in ords:
                k = ords.index(i)
                require(frame.pts == pts[k] and frame.time_base == tb, 'native PTS')
                require(hashlib.sha256(frame.to_ndarray().tobytes()).hexdigest() == row['dense_decoded_sha256'][k], 'decoded plane')
                rgb.append(hashlib.sha256(frame.to_ndarray(format='rgb24').tobytes()).hexdigest())
            if i%stride == 0:
                marks[i] = frame
                if len(marks)>17:
                    stride *= 2
                    marks = {j:f for j,f in marks.items() if j%stride==0}
        marks[i] = frame
        sample = [min(marks,key=lambda j:abs(j-i*k/4)) for k in range(5)]
        require(len(set(sample))==5 and len(rgb)==8,'probe coverage')
        h = []
        for k in sample:
            im = marks[k].to_ndarray(format='gray')
            y,x = (v//2 for v in im.shape)
            rad = min(y,x)
            h.append([phash(im),phash(im[y-rad:y+rad,x-rad:x+rad])])
    return dict(sample_id=row['sample_id'],rgb_sha256=rgb,phash=h)


def candidates(root,cfg):
    g = root/cfg['parent_cache']
    require(digest(g/'summary.json')==cfg['summary_sha256'],'source manifest')
    s = json.loads((g/'summary.json').read_bytes())
    require(s['xclip_weight_sha256']==cfg['xclip_sha256'] and s['exact_grid'] and
            digest(g/'dense.pt')==s['dense_cache_sha256'] and digest(g/'qualification.jsonl')==s['qualification_sha256'], 'source seals')
    dense = torch.load(g/'dense.pt',mmap=True,weights_only=True,map_location='cpu')
    docs = {z['sample_id']:z for z in map(json.loads,(g/'qualification.jsonl').open())
            if z['eligible'] and z['split']=='train' and z['label']==1}
    selected, by_group, by_file = [], defaultdict(dict), defaultdict(set)
    for i,r in enumerate(dense['rows']):
        if r['split']!='train' or r['label']!=1:
            continue
        q = docs[r['sample_id']]
        require(all(q[k]==r[k] for k in ('generator','label','ancestor_id','expected_sha256','dense_pts','dense_ordinals',
               'dense_decoded_sha256','source_video_id','path','split')), 'training identity')
        require(q['generator'] in NAMES and q['archive_role']==q['generator'] and
                q['ancestor_id']=='youtube:'+q['source_video_id'], 'training source')
        by_group[r['ancestor_id']][r['generator']] = i
        by_file[r['expected_sha256']].add(r['ancestor_id'])
        selected.append(q)
    require(len(selected)==798 and len(by_group)==399 and all(len(q)==2 for q in by_group.values()),'paired training candidates')
    shared = {tuple(sorted(v)) for v in by_file.values() if len(v)>1}
    require(len(shared)==1 and len(by_file)==796, 'shared media counts')
    left,right = next(iter(shared))
    require(len([k for k in by_file.values() if len(k)>1])==2 and len({left,right})==2,'linked pair')
    return selected, by_group, {right:left}, dense


def screen(work, entries):
    inp,out = work/'screen.txt', work/'parents.txt'
    with inp.open('x') as f:
        print(len(entries),file=f)
        for q in entries:
            print(' '.join(t for pair in q['phash'] for t in pair),file=f)
        for q in entries:
            print(' '.join(q['rgb_sha256']),file=f)
    binary = work/'screen'
    subprocess.run(['g++','-O3','-std=c++17','-o',str(binary),str(Path(__file__).with_name('phash_screen.cpp'))],check=True)
    subprocess.run([str(binary),str(inp),str(out)],check=True)
    n,*roots = list(map(int,out.read_text().split()))
    require(n == len(roots) == len(entries), 'component indexing')
    return roots


def main(root,work,cfg):
    start = time.monotonic()
    torch.set_num_threads(1)
    q,by_group,merged,dense = candidates(root,cfg)
    src = root/'snn_event_20261225_v1/data'
    require(digest(src/'cohort.jsonl') == SEALS['data/cohort.jsonl'], 'cohort digest')
    cohort = {i['sample_id']:i for i in map(json.loads,(src/'cohort.jsonl').open())}
    old = []
    for tag,stamp in SURVEY.items():
        path = src/'survey'/(tag+'.jsonl')
        require(digest(path)==stamp,'survey fingerprint seal')
        for item in map(json.loads,path.open()):
            if item['sample_id'] in cohort:
                match = cohort[item['sample_id']]
                require(not item['reject'] and all(item[k]==match[k] for k in ['rgb_sha256','expected_sha256']), 'screen identity')
                old.append(item)
    require(len(old)==len(set(i['sample_id'] for i in old))==23557,'screen panel')
    with ProcessPoolExecutor(max_workers=4) as pool:
        new = []
        for i,item in enumerate(pool.map(probe,q,chunksize=2)):
            require(item['sample_id']==q[i]['sample_id'],'probe row order')
            new.append(item)
            if i%80==0: print('screen',i+1,len(q),flush=True)
    save_json(work/'new.json',new)
    roots = screen(work,old+new)
    old_groups = set(roots[:len(old)])
    old_ids = {row['ancestor_id'] for row in cohort.values()}
    old_files = {row['expected_sha256'] for row in cohort.values()}
    conflicts = defaultdict(set)
    by_content = defaultdict(set)
    for z,group in zip(q,roots[len(old):],strict=True):
        unit = merged.get(z['ancestor_id'],z['ancestor_id'])
        if z['sample_id'] in cohort or z['ancestor_id'] in old_ids: conflicts['id'].add(unit)
        if z['expected_sha256'] in old_files: conflicts['file'].add(unit)
        if group in old_groups: conflicts['image'].add(unit)
        by_content[group].add(unit)
    for v in by_content.values():
        if len(v)>1: conflicts['internal_link'].update(v)
    excluded = set().union(*conflicts.values())
    keys = sorted(set(by_group)-set(merged)-excluded)
    save_json(work/'eligible.json',keys)
    report = dict(verified=True,script=digest(Path(__file__)),index=digest(Path(__file__).with_name('phash_screen.cpp')),
                  anchors=SURVEY,rows=len(q),checked_against=len(old),units=len(by_group)-len(merged),
                  eligible=len(keys),excluded_units=len(excluded),cause={k:len(v) for k,v in conflicts.items()},
                  formats={k:dict(Counter('%dx%d:%s'%(r['stream']['width'],r['stream']['height'],r['stream']['avg_frame_rate'])
                           for r in q if r['generator']==k)) for k in NAMES},
                  seals={i:digest(work/i) for i in ('new.json','eligible.json','parents.txt')},elapsed_s=time.monotonic()-start)
    save_json(work/'receipt.json',report)
    print(report,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path.cwd(),json.loads(Path(sys.argv[2]).read_bytes()))
