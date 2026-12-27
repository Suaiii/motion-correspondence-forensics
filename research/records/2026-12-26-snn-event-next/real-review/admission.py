"""Independent P0-R roster and collision audit. stdin on the cloud; summary only."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import csv
import json
import re
import numpy as np

P = Path('/root/autodl-tmp/cvpr27')
R = P/'runs/snn_event_next_20261226_v1/real'
C = R/'code/5eb2b8a'
T = P/'data/genvideo_n3_20261201/upstream/k400_train_annotations.csv'

def check(x, label):
    if not x:
        raise ValueError(label)

def read(p):
    return json.loads(p.read_bytes())

def jsonl(p):
    with p.open() as f:
        return list(map(json.loads, f))

def h(p):
    return sha256(p.read_bytes()).hexdigest()

def fingerprint_review(rows, prior_n):
    # Rebuild every candidate/old and distinct candidate/candidate pair by XOR + popcount.
    # Atomic comparison: >=3/5 close full OR >=3/5 close crops OR identical 8 RGB.
    with (R/'hash-input').open() as f:
        n = int(next(f)); check(n==prior_n+len(rows), 'bank length')
        signatures = np.array([[int(v,16) for v in next(f).split()] for _ in range(n)],dtype=np.uint64)
        rgb = [tuple(next(f).split()) for _ in range(n)]
        check(not f.read().strip() and all(len(x)==8 for x in rgb), 'signature dimensions')
    check(signatures.shape==(n,10),'signature shape')
    for i,r in enumerate(rows,prior_n):
        check([int(t,16) for pair in r['phash'] for t in pair]==signatures[i].tolist() and
              tuple(r['rgb_sha256'])==rgb[i], 'new signatures')
    counts = Counter(rgb)
    rgb_hits = {i for i in range(prior_n,n) if counts[rgb[i]]>1}
    near = set(); old_edges = new_edges = 0
    # Compare each candidate only to earlier indices. No need to cluster old-only pairs:
    # any non-singleton component touching a new video has an incident edge at that video.
    for k in range(prior_n,n,32):
        end = min(k+32,n)
        z = np.bitwise_count(signatures[k:end,None,:]^signatures[None,:end,:])<=6
        close = (z[...,0::2].sum(-1)>=3)|(z[...,1::2].sum(-1)>=3)
        for a,b in zip(*np.nonzero(close)):
            i,j = int(a+k), int(b)
            if i<=j:
                continue
            near.add(i)
            if j<prior_n:
                old_edges += 1
            else:
                near.add(j)
                new_edges += 1
    with (R/'parents').open() as f:
        check(int(next(f))==n, 'parent length')
        roots = list(map(int,f))
    cc = Counter(roots)
    check(len(roots)==n and near|rgb_hits=={i for i in range(prior_n,n) if cc[roots[i]]>1}, 'cluster endpoints')
    return {rows[i-prior_n]['uid'] for i in near|rgb_hits}, dict(n_old=prior_n,n_new=len(rows),
        pairs=(n+prior_n-1)*len(rows)//2, rgb_endpoints=len(rgb_hits),phash_endpoints=len(near),
        prior_links=old_edges,new_links=new_edges,quarantined=len(near|rgb_hits),parent_endpoints_agree=True)

def main():
    cfg = read(C/'real.json'); report=read(R/'admission.json')
    check(h(C/'real.json')==report['config']=='e0e35b6c0d564d20f0d54ef00b5748736596cbefec37e4887cd47430bad1aa56','configuration')
    check(h(C/'next_kval.py')==report['script']=='b6d549e6da1e9927effaa917d7e55edfb3c26eeced4714974ddbd4f20a5d559e','inventory code')
    check(h(C/'next_real.py')=='63bd1c15421b4d6b1012e1a70495f4047749bf34135f2ec6b3eed21557740a8d','render code')
    check(h(T)==cfg['train_sha256'] and h(R/'val.csv')==cfg['validation_sha256'],'official rosters')
    with T.open() as f:
        train = {r['youtube_id'] for r in csv.DictReader(f) if r['split']=='train'}
    with (R/'val.csv').open() as f:
        val = {(r['youtube_id'],int(r['time_start']),int(r['time_end'])):r['label']
               for r in csv.DictReader(f) if r['split']=='val'}
    parts = []
    for i in range(4):
        q = jsonl(R/f'part_{i}.jsonl')
        check(len(q)==1000 and all(r['part']==i for r in q),'part inventory')
        parts.extend(q)
    check(parts==jsonl(R/'inventory.jsonl') and h(R/'inventory.jsonl')==report['inventory_sha256'],'inventory order')
    check(len({x['uid'] for x in parts})==len(parts)==4000 and sum(x['nbytes'] for x in parts)==report['media_bytes'],'unique raw IDs')
    check(not train.intersection(x['uid'] for x in parts),'upstream ID overlap')
    labels={}; tech=[]; rejected=Counter(); formats=Counter()
    for item in parts:
        crop = item['name']; uid = item['uid']; key = (uid,item['start'],item['end'])
        check(not item['reject'] and key in val and crop==f'{uid}_{key[1]:06d}_{key[2]:06d}.mp4','annotation timeline')
        labels[uid] = val[key]
        row = read(R/'inspect'/Path(crop).with_suffix('.json'))
        check(row['expected_sha256']==item['sha256'] and row['name']==crop and row['uid']==uid and
              row['sample_id']=='youtube:'+uid and row['path']==str(R/'media'/crop),'inspection identity')
        if row['reject']:
            rejected[row['reject']]+=1
            continue
        pts = [Fraction(t) for t in row['pts']]; ords = row['ordinals']
        check(len(pts)==len(ords)==8 and ords[0]==0 and ords[-1]<row['count'] and
              all(a<b for a,b in zip(ords,ords[1:])) and all(a<b for a,b in zip(pts,pts[1:])) and
              all(abs(v-pts[0]-Fraction(k,8))<=Fraction(1,16) for k,v in enumerate(pts)) and
              Fraction(row['span'])>=Fraction(7,8),'sampling')
        tech.append(row)
    check(rejected==report['rejected'],'inspection counts')
    bad, clashes = fingerprint_review(tech,report['prior_fingerprints'])
    check(len(bad)==report['clustered'] and report['previous_overlap']==0,'admission exclusions')
    kept = sorted((x for x in tech if x['uid'] not in bad), key=lambda r:sha256(('p0r1:'+r['uid']).encode()).digest())
    check(len(kept)==report['admitted'] and report['allowed'],'admitted total')
    # Compare replayed manifest digest only. Never open reserve.jsonl or linked video files.
    diag = jsonl(R/'diagnose.jsonl')
    check(diag==kept[1000:3000] and h(R/'diagnose.jsonl')==report['diagnose']['digest'],'selected diagnostics')
    for key, start, end in (('reserve',0,1000),('diagnose',1000,3000)):
        stamp = sha256(b''.join((json.dumps(x,sort_keys=True)+'\n').encode() for x in kept[start:end])).hexdigest()
        check(stamp==report[key]['digest'] and report[key]['n']==end-start,'split replay')
    rendered = jsonl(R/'render32/results.jsonl')
    rr = read(R/'render32/render.json')
    check(rr['digest']==h(R/'render32/results.jsonl') and rr['n']==len(rendered)==len(diag) and not rr['rejected'],'render count')
    check(sum(r['n'] for r in rendered)==rr['frames'],'frame sum')
    for row,t in zip(diag,rendered,strict=True):
        check(row['sample_id']==t['sample_id'] and row['expected_sha256']==t['original'] and row['count']==t['n'] and
              list(map(Fraction,row['pts']))==list(map(Fraction,t['pts'])) and len(t['full_pts_sha256'])==64,'render row')
        formats[(row['width'],row['height'],str(Fraction(row['fps'])),row['codec'],row['pix_fmt'])]+=1
    check(len(set(x['sha256'] for x in rendered))==len(rendered),'unique CRF32 digests')
    roster = Counter(labels[x['uid']] for x in diag)
    files = ['admission.json','inventory.jsonl','parents','hash-input','diagnose.jsonl','render32/results.jsonl','render32/render.json']
    summary = dict(verified=True, config_sha256=report['config'],train_ids=len(train),val_segments=len(val),
        validation_annotation_ids_overlapping_train=len({k[0] for k in val}&train),official_rosters=[h(T),h(R/'val.csv')],
        inventory_train_id_matches=0,parts=[1000]*4,exact_val_segments=len(parts),technical_rejects=rejected,
        verified_accepted_timelines=len(tech), pair_screen=clashes, admitted=len(kept), reserve_replayed_digest_ok=True,
        diagnose=len(diag),diagnose_reserve_id_overlap=0,unused=len(kept)-3000,rendered=len(rendered),
        matched_frame_counts=rr['frames'],action_labels_diagnose=len(roster),diagnose_action_n_range=[min(roster.values()),max(roster.values())],
        formats=len(formats),files={f:h(R/f) for f in files},numpy=np.__version__,
        not_repeated=['media decoding','rejected timelines','archive transport','reserve file access','upstream encoder history'])
    print(json.dumps(summary,indent=2,sort_keys=True))

if __name__=='__main__':
    main()
