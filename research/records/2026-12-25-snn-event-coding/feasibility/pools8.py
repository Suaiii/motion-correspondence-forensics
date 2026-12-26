"""Only read existing N3 manifest & video stream headers. No decoding, model or split assignment."""
import av, hashlib, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from fractions import Fraction

manifest = Path('/root/autodl-tmp/cvpr27/runs/r016_training_20261201/n3/manifest.jsonl')
assert hashlib.sha256(manifest.read_bytes()).hexdigest() == '0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838'
groups = defaultdict(list)
rows = list(map(json.loads,manifest.read_text().splitlines()))
assert len(rows) == 38044
for r in rows:
    groups[(r['split'],r['generator'] or r['real_source'])].append(r)
for key in ('sample_id','ancestor_id','expected_sha256'):
    assert len({r[key] for r in rows if r[key]}) == len(rows)
def inspect(r):
    with av.open(r['path']) as c:
        s = c.streams.video[0]
        fps = s.average_rate
        ok = bool(fps and fps>=8 and s.frames>=8 and s.duration and s.duration*s.time_base>=Fraction(7,8))
        return ok, str(fps), (s.width,s.height), s.codec_context.name
print('split,source,total,header_candidate,distinct_fps,top_fps,top_fps_n,top_size,top_size_n,top_codec,top_codec_n',flush=True)
support={}
with ThreadPoolExecutor(max_workers=8) as pool:
    for (sp,g),rs in sorted(groups.items(),reverse=True):
        if g=='msrvtt':
            continue
        data=[]
        for i in range(0,len(rs),1500):
            data.extend(pool.map(inspect,rs[i:i+1500]))
        ok,rate,size,codec = zip(*data)
        support[g] = Counter((fps,wh,c) for valid,fps,wh,c in data if valid)
        main=lambda x:Counter(x).most_common(1)[0]
        (w,h),n=main(size)
        print(sp,g,len(rs),sum(ok),len(set(rate)),*main(rate),f'{w}x{h}',n,*main(codec),sep=',',flush=True)
print('source,fake_candidate,real_shared,fake_shared,capacity_one_to_one,shared_modes')
real=support['kinetics400']
for g,gen in sorted(support.items()):
    if g=='kinetics400':continue
    pair=real & gen
    print(g,sum(gen.values()),sum(real[k] for k in pair),sum(gen[k] for k in pair),sum(pair.values()),len(pair),sep=',')
