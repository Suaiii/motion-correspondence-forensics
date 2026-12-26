"""CPU-only paired full-video H.264 render. No training media or prediction access."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from base import (CFG, DATA, DEV, COMMIT, HERE, check, digest, exclusive, lines,
                  put, read, room, sha, source)

COHORT = '74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f'
FOLDER = DATA/'render32'
ARGS = ('-hide_banner','-loglevel','error','-nostdin','-threads','1','-filter_threads','1',
        '-noautorotate','-copyts','-i','{source}','-map','0:v:0','-an','-sn','-dn',
        '-map_metadata','-1','-vsync','0','-c:v','libx264','-threads','1','-crf','32',
        '-preset','veryfast','-pix_fmt','yuv420p','-enc_time_base','-1',
        '-video_track_timescale','{scale}','-f','mp4','-y','{dest}')


def inputs():
    seal = read(DATA/'survey/admission.ready.json')
    check(sha(DATA/'cohort.jsonl') == COHORT == seal['cohort_sha256'], 'cohort')
    dev = {r['sample_id']:r for r in lines(DATA/'cohort.jsonl') if r['split']==DEV}
    check(len(dev)==10557,'development denominator')
    for part in ('pilot','full'):
        p = DATA/'survey'/(part+'.jsonl')
        check(sha(p)==seal['survey_sha256'][part],'survey')
        for r in lines(p):
            if r['sample_id'] not in dev:
                continue
            t = dev[r['sample_id']]
            check(t['expected_sha256']==r['expected_sha256'] and t['native_pts']==r['pts']
                  and 'width' not in t and not r['reject'],'survey row')
            t.update({k:r[k] for k in ('width','height','count','time_base','codec')})
    fails = [dict(sample_id=s,width=x['width'],height=x['height'],source=source(x),
                  reason='odd_geometry_libx264_420') for s,x in dev.items()
             if x['width']%2 or x['height']%2]
    check(len(fails)==13 and all(x['source']=='WildScrape' for x in fails),'odd dimensions')
    return list(dev.values()), fails


def sample(docs, n):
    strata = defaultdict(list)
    for x in docs:
        strata[source(x)].append(x)
    first = []
    for k,group in sorted(strata.items()):
        group.sort(key=lambda t:digest('evt1:render:'+t['sample_id']))
        first.extend(group[:n*(3 if k in CFG['split'] else 1)])
    ids = {x['sample_id'] for x in first}
    return first+sorted([x for x in docs if x['sample_id'] not in ids],
                        key=lambda t:digest('evt1:render:'+t['sample_id']))


def timestamps(path,row,rendered):
    import av
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        check((stream.width,stream.height)==(row['width'],row['height']), 'geometry')
        if rendered:
            check(stream.codec_context.name=='h264' and stream.pix_fmt=='yuv420p', 'output format')
        pts = [frame.pts*frame.time_base for frame in clip.decode(stream)]
        check(len(pts)==row['count'] and all(a<b for a,b in zip(pts,pts[1:])), 'decode length or PTS')
        check([str(pts[j]) for j in row['ordinals']]==row['native_pts'],'selected frames changed')
        return pts


def paths(sid):
    p = FOLDER/'clips'/digest(sid)
    return p.with_suffix('.mp4'), p.with_suffix('.json')


def render(row):
    room(512<<20)
    sid = row['sample_id']
    path, marker = paths(sid)
    base = dict(sample_id=sid, original=row['expected_sha256'], n=row['count'],
                pts=row['native_pts'], command_sha256=digest(' '.join(ARGS)))
    if marker.is_file():
        prev = read(marker)
        check(all(prev[k]==v for k,v in base.items()) and sha(path)==prev['sha256'], 'prior render')
        return prev
    title = path.with_suffix('.partial.mp4')
    check(sha(row['path'])==row['expected_sha256'],'source hash')
    params = dict(source=row['path'],dest=str(title),scale=Fraction(row['time_base']).denominator)
    p = subprocess.run(['ffmpeg',*(arg.format(**params) for arg in ARGS)],capture_output=True,timeout=900)
    check(p.returncode==0, ('ffmpeg',sid,p.stderr.decode(errors='replace')[-350:]))
    before = timestamps(row['path'],row,False)
    check(timestamps(title,row,True)==before, ('native timeline',sid))
    payload = dict(**base,bytes=title.stat().st_size,sha256=sha(title),
                   full_pts_sha256=digest(','.join(map(str,before))))
    if path.exists():
        check(sha(path)==payload['sha256'],'unsealed output mismatch')
    os.replace(title,path)
    put(marker,payload)
    return payload


def main(stage):
    import av
    check(stage in ('pilot','all'), 'stage')
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'render is CPU only')
    clean = read(DATA/'clean.ready.json')
    check(clean['verified'] is True and clean['cohort']==COHORT, 'clean first')
    docs, fails = inputs()
    skipped = {r['sample_id'] for r in fails}
    chosen = sample([x for x in docs if x['sample_id'] not in skipped],8)
    check(len(chosen)==10544, 'render population')
    (FOLDER/'clips').mkdir(exist_ok=True,parents=True)
    version = dict(commit=COMMIT,cohort=COHORT,ffmpeg=subprocess.check_output(
        ['ffmpeg','-version'],text=True).splitlines()[0],av=av.__version__,
        ffmpeg_sha256=sha('/usr/bin/ffmpeg'),args=list(ARGS),script=sha(HERE/'transcode.py'))
    pin = FOLDER/'identity.json'
    if pin.exists():
        check(read(pin)==version,'render identity')
    else:
        put(pin,version)
    if stage=='pilot':
        chosen = chosen[:128]
    else:
        check(read(FOLDER/'pilot.json')['completed']==128,'validate pilot first')
    start = time.monotonic()
    output = []
    with ProcessPoolExecutor(max_workers=7) as pool:
        for done, meta in enumerate(pool.map(render,chosen,chunksize=1),1):
            check(meta['sample_id']==chosen[done-1]['sample_id'],'completion order')
            output.append(meta)
            if done%64==0 or done==len(chosen):
                elapsed = time.monotonic()-start
                status = dict(completed=done,total=len(chosen),stage=stage,seconds=elapsed,
                              eta_s=(len(chosen)-done)*elapsed/done,free=room(),
                              bytes=sum(x['bytes'] for x in output))
                put(FOLDER/'progress.json',status)
                print(json.dumps(status),flush=True)
    receipt = dict(**version, **status, verified=True, failed=fails, requested=len(docs),
                   frames=sum(x['n'] for x in output), counts=dict(Counter(map(source,chosen))),
                   outputs_sha256=digest(json.dumps(output,sort_keys=True)))
    put(FOLDER/(stage+'.json'),receipt)


if __name__ == '__main__':
    with exclusive('render32'):
        main(sys.argv[1])
