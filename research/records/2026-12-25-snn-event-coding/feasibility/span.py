"""Read-only, fixed N3 development sample; count native-time and RGB eligibility, no model."""
import av
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

manifest = Path('/root/autodl-tmp/cvpr27/runs/r016_training_20261201/n3/manifest.jsonl')
assert sha256(manifest.read_bytes()).hexdigest() == '0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838'
groups = defaultdict(list)
for row in map(json.loads, manifest.read_text().splitlines()):
    groups[(row['split'], row['generator'] or row['real_source'])].append(row)

def audit(row):
    p = Path(row['path'])
    assert sha256(p.read_bytes()).hexdigest() == row['expected_sha256']
    frames, pts, hashes = [], [], {}
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        s.thread_count = 1
        for frame in c.decode(s):
            assert frame.pts is not None and frame.time_base is not None
            t = frame.pts * frame.time_base
            assert not pts or t > pts[-1]
            pts.append(t)
            frames.append(frame)
            if t - pts[0] >= F(7, 3):
                break
        result = []
        for count, hz in ((8, 8), (8, 3), (6, 3)):
            targets = [pts[0] + F(i, hz) for i in range(count)]
            indices = [min(range(len(pts)), key=lambda j: abs(pts[j] - v)) for v in targets]
            coverage = pts[-1] >= targets[-1]
            ok = coverage and len(set(indices)) == count and max(abs(pts[i]-v) for i,v in zip(indices,targets)) <= F(1,2*hz)
            if ok:
                for i in indices:
                    if i not in hashes:
                        hashes[i] = sha256(frames[i].to_ndarray(format='rgb24').tobytes()).digest()
            result.extend((coverage, ok, ok and len({hashes[i] for i in indices}) == count))
        return result

assert sum(map(len,groups.values())) == 38044 and len(groups) == 14
print('split,source,total,sample,span8_8,pts8_8,rgb8_8,span8_3,pts8_3,rgb8_3,span6_3,pts6_3,rgb6_3')
with ThreadPoolExecutor(max_workers=4) as pool:
    for key, group in sorted(groups.items()):
        subset = sorted(group, key=lambda x: sha256(('audit-20261225:'+x['sample_id']).encode()).hexdigest())[:32]
        counts = [sum(v) for v in zip(*pool.map(audit, subset))]
        print(*key, len(group), len(subset), *counts, sep=',', flush=True)
