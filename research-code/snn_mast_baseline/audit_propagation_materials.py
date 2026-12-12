"""Inventory score-blind development pair candidates without opening sealed material."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import av
import numpy as np


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def rows(path):
    with path.open() as f: return [json.loads(x) for x in f]


def decode(p, expected):
    if not p.is_file(): return dict(file=False)
    if digest(p)!=expected: return dict(file=True,hash_match=False)
    try:
        with av.open(str(p)) as c:
            s=c.streams.video[0]; s.codec_context.thread_count=1; pts=[]; last=None; movement=[]
            for f in c.decode(s):
                if f.pts is None or f.time_base is None: raise ValueError('missing presentation timestamp')
                t=f.pts*f.time_base
                if pts and t<=pts[-1]: raise ValueError('nonmonotonic presentation timestamp')
                arr=f.reformat(width=64,height=64,format='gray').to_ndarray().astype(np.float32)
                if last is not None: movement.append(float(abs(arr-last).mean()))
                last=arr; pts.append(t)
                if t-pts[0]>=1: break
            if not pts or pts[-1]-pts[0]<1: raise ValueError('less than one second of native PTS')
            return dict(file=True,hash_match=True,window=True,fps=str(s.average_rate),time_base=str(s.time_base),
                relative_pts=list(map(str,[t-pts[0] for t in pts])),geometry=[s.width,s.height,str(s.sample_aspect_ratio)],
                codec=s.codec_context.name,pixel_format=s.codec_context.pix_fmt,duration=str(pts[-1]-pts[0]),
                mean_adjacent_luma_mae=float(np.mean(movement)))
    except (ValueError,av.error.FFmpegError) as e: return dict(file=True,hash_match=True,window=False,error=str(e))


def inspect(cfg, out):
    b=Path(cfg['comgen']); others=Path(cfg['video_evidence']); n3=Path(cfg['n3']); old=Path(cfg['paired_controls'])
    files={k:digest(p) for k,p in [('comgen',b),('video_evidence',others),('n3',n3),('paired_controls',old)]}
    stage=defaultdict(Counter); candidates=[]; d={}
    for r in rows(b):
        if r['scope']!='historical' or r['role']!='profile': raise ValueError('Unexpected ComGen scope')
        p=Path('data')/r['path']; d[r['sample_id']]=decode(p,r['sha256'])
        candidates.append(dict(source='ComGen archive',asset=r['sample_id'],candidate_group=r['reference_group'],
            generator=r['generator'] or 'real',sha256=r['sha256'],path=str(p),lineage=r['ancestry_status'],
            license=r['license'],technical=d[r['sample_id']]))
    by=defaultdict(dict)
    for r in candidates:
        m=by[r['candidate_group']]
        if r['generator'] in m: raise ValueError('duplicate nominal pair')
        m[r['generator']]=r
    com={}
    for gen in ('Sora','VEO3'):
        c=stage[gen]; pairs=[(m['real'],m[gen]) for m in by.values() if {'real',gen}<=m.keys()]; c['nominal_reference_links']=len(pairs)
        clean=[(a,b) for a,b in pairs if a['technical'].get('window') and b['technical'].get('window')]; c['both_hash_and_native_window']=len(clean)
        same_fps=[(a,b) for a,b in clean if a['technical']['fps']==b['technical']['fps']]; c['then_same_native_fps']=len(same_fps)
        identical=[(a,b) for a,b in same_fps if a['technical']['relative_pts']==b['technical']['relative_pts']]; c['then_same_rational_pts']=len(identical)
        geo=[(a,b) for a,b in identical if a['technical']['geometry']==b['technical']['geometry'] and a['technical']['pixel_format']==b['technical']['pixel_format']]; c['then_same_geometry']=len(geo)
        c['then_verified_lineage_split_export_and_motion']=0
        c['independent_same_geometry']=sum(a['technical']['geometry']==b['technical']['geometry'] for a,b in clean)
        com[gen]=dict(technical_pairs=c,valid_strict=0, fps_by_role={k:dict(Counter(r['technical'].get('fps','missing') for r in candidates if r['generator']==k)) for k in ('real',gen)},
            motion_range_by_role={k:[min(x),max(x)] if x else [] for k in ('real',gen) for x in [[r['technical']['mean_adjacent_luma_mae'] for r in candidates if r['generator']==k and r['technical'].get('window')]]})
    evidence=defaultdict(Counter)
    for r in rows(others):
        # Read manifest accounting only for held-out names; never open any of their media.
        g=r['generator']; cc=evidence[g]; cc['listed']+=1
        cc[f"split:{r['split']}"]+=1; cc[f"link:{r['content_pairing']}"]+=1; cc[f"lineage:{r['ancestor_status']}"]+=1
        if r['split'] in ('train','val') and r['status']=='ok': cc['existing_development_status_ok']+=1
    genvideo=defaultdict(Counter)
    for r in rows(n3):
        x=genvideo[r['generator'] or r['real_source']]; x[r['split']]+=1; x['explicit_pair_link']+=int(bool(r.get('source_video_id') or r.get('paired_original_sha256')))
    ov=rows(old); controls={r['ancestor_id'] for r in ov if r['condition']=='original'}
    out.mkdir(parents=True,exist_ok=False)
    list_path=out/'candidate_detail.jsonl'
    with list_path.open('x') as f:
        for c in candidates: f.write(json.dumps(c,allow_nan=False)+'\n')
    return dict(receipt_sha256=files,comgen=com,genvideo_n3=genvideo,video_evidence=evidence,
        paired_workflow_only=dict(clips=sum(r['condition']=='original' for r in ov),anchors=len(controls)),
        historical_aigvdb_strict={'triplets':0,'groups_previously_audited':1000,'repeated':False},
        missing=['explicit reference-to-export SHA mapping','generation or capture timebase and source segment',
                 'native-output geometry/SAR/rotation and verified encoding/export history',
                 'lineage isolation and matched motion coverage across development sources'],
        candidate_detail_sha256=digest(list_path),admitted_strict_pairs=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); a=p.parse_args()
    r=inspect(json.loads(a.config.read_text()),a.output)
    (a.output/'summary.json').write_text(json.dumps(dict(code_commit=a.commit,config_sha256=digest(a.config),**r),indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
