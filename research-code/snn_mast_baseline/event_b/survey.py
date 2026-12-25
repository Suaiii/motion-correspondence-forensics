"""CPU multiframe lineage audit; only reads unsealed historic N3 media."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from time import perf_counter
from collections import Counter, defaultdict
import os, sys
import av, cv2, numpy as np
from base import (CFG, DATA, COMMIT, DEV, N3, check, digest, exclusive, lines, manifest,
                  pilots, read, room, sha, emit, put, source, HERE)
cv2.setNumThreads(1)


def choose(pts):
    targets=[pts[0]+F(k,8) for k in range(8)]
    ids=[min(range(len(pts)),key=lambda i:abs(pts[i]-t)) for t in targets]
    if pts[-1]<targets[-1]:return [],'short'
    if len(set(ids))!=8:return [],'repeated_pts'
    if max(abs(pts[i]-t) for i,t in zip(ids,targets))>F(1,16):return [],'off_grid'
    return ids,''


def phash(frame):
    arr=frame.to_ndarray(format='gray')
    h,w=arr.shape;rad=min(h,w)//2
    c=arr[h//2-rad:h//2+rad,w//2-rad:w//2+rad]
    def fingerprint(image):
        small=cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
        z=cv2.dct(small)[:8,:8].copy().ravel()
        z[0]=0
        return np.packbits(z>np.median(z[1:])).tobytes().hex()
    return [fingerprint(a) for a in (arr,c)]


def inspect(row):
    p=row['path']; check(sha(p)==row['expected_sha256'],'media hash')
    report=dict(sample_id=row['sample_id'],n3_index=row['n3_index'],expected_sha256=row['expected_sha256'])
    def reject(s):return dict(report,reject=s)
    t0=perf_counter()
    with av.open(p) as c:
        s=c.streams.video[0];s.thread_count=1
        report.update(width=s.width,height=s.height,fps=str(s.average_rate),codec=s.codec_context.name,
                      pix_fmt=s.codec_context.pix_fmt,time_base=str(s.time_base),frames_header=s.frames)
        prev=None; count=0; step=1; marks={}; head=[]; times=[]; indices=[]
        for i,fr in enumerate(c.decode(s)):
            if fr.pts is None or fr.time_base is None:return reject('missing_time')
            if fr.width!=s.width or fr.height!=s.height:return reject('geometry_change')
            time=fr.pts*fr.time_base
            if prev is not None and time<=prev:return reject('unordered_time')
            prev=time;count=i+1
            if not indices:
                head.append(fr); times.append(time)
                if time-times[0]>=F(7,8):
                    indices,reason=choose(times)
                    if reason:return reject(reason)
                    report.update(ordinals=indices,pts=[str(times[k]) for k in indices],
                                  rgb_sha256=[sha256(head[k].to_ndarray(format='rgb24').tobytes()).hexdigest() for k in indices])
                    head=[]
            # Keep <=17 dyadic keyframes across the *decoded* sequence, independent of header fps.
            if i%step==0:
                marks[i]=fr
                if len(marks)>17:
                    step*=2;marks={j:v for j,v in marks.items() if not j%step}
        if not indices:return reject('short')
        marks[count-1]=fr
        points=[min(marks,key=lambda j:abs(j-(count-1)*k/4)) for k in range(5)]
        check(len(set(points))==5 and points[-1]==count-1,'insufficient multiframe positions')
        report.update(count=count,span=str(prev-times[0]),phash_indices=points,
                      phash=[phash(marks[i]) for i in points],seconds=perf_counter()-t0,reject='')
        return report


def check_rows(rows,inventory):
    check(len(rows)==len(inventory) and all(all(x[k]==r[k] for k in ('sample_id','n3_index','expected_sha256'))
          for x,r in zip(rows,inventory,strict=True)), 'survey order')


def survey(mode):
    out=DATA/'survey';out.mkdir(parents=True,exist_ok=True)
    docs=manifest();sample=pilots(docs);picked={r['sample_id'] for r in sample}
    rest=[r for r in docs if r['sample_id'] not in picked]
    if mode=='pilot':blocks=[sample]
    else:
        check((out/'pilot.ready.json').exists(),'pilot incomplete')
        blocks=[rest[i:i+256] for i in range(0,len(rest),256)]
    start=perf_counter();done=[];ingest=0
    binding=dict(script=sha(HERE/'survey.py'),config=sha(HERE/'config.json'),base=sha(HERE/'base.py'),manifest=sha(N3))
    with ProcessPoolExecutor(CFG['workers']) as pool:
        for i,block in enumerate(blocks):
            room();p=out/f'{mode}.{i:03}.jsonl';q=p.with_suffix('.json')
            if q.exists():
                saved=read(q)
                check(saved['sha256']==sha(p) and saved['binding']==binding,'invalid survey shard')
                reports=lines(p)
            else:
                reports=list(pool.map(inspect,block));check_rows(reports,block)
                emit(p,reports);put(q,dict(commit=COMMIT,sha256=sha(p),binding=binding))
            check_rows(reports,block);done.extend(reports);ingest+=sum(x.get('count',0) for x in reports)
            sec=perf_counter()-start
            status=dict(mode=mode,commit=COMMIT,completed=len(done),seconds=sec,frames=ingest,
                        rejected=Counter(x['reject'] for x in done if x['reject']),free=room(),binding=binding)
            print('survey',mode,i,len(done),round(sec,1),status['rejected'],flush=True)
            put(out/f'{mode}.progress.json',status)
    all_file=out/f'{mode}.jsonl';emit(all_file,done)
    put(out/f'{mode}.ready.json',dict(status,sha256=sha(all_file)))

if __name__=='__main__':
    check(sys.argv[1] in ('pilot','full'),'mode')
    with exclusive('survey'):
        survey(sys.argv[1])
