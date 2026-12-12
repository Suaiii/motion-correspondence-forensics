"""Profile E2 decode and verify cache reuse preserves pixels and time metadata."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import av
import numpy as np
import torch

from audit_native_windows import file_hash, read_jsonl
from cache_native_pairs import normalize_pixels
from e2_phase import reextract
from p08_followup import write_json


def stamp(x): return hashlib.sha256(x).hexdigest()


def track(row, offsets, near, cache=None, write_cache=False, policy=None):
    begin=perf_counter(); measures=[]
    def normalize(arrays):
        wall=perf_counter(); delays={}
        if cache is None:
            value=normalize_pixels(arrays,profile=delays)
        else:
            array=np.stack(arrays)
            key=stamp(f'{policy}:{array.shape}:rgb24:8Hz'.encode()+array.tobytes())
            path=cache/f'{key}.npy'
            if path.is_file():
                saved=torch.from_numpy(np.load(path,allow_pickle=False))
                # Preserve the producer's THWC storage before flatten-order-dependent MAE reductions.
                value=saved.permute(0,2,3,1).contiguous().permute(0,3,1,2).float().div_(255)
                delays['cache_hit']=True
            elif write_cache:
                value=normalize_pixels(array,profile=delays)
                array=value.mul(255).round().byte().numpy()
                with path.open('xb') as f: np.save(f,array,allow_pickle=False)
                delays['cache_hit']=False
            else:
                raise ValueError('missing or inconsistent preprocessing cache key')
        measures.append(dict(**delays,wall=perf_counter()-wall))
        return value
    detail, views=reextract(row,offsets,near,normalizer=normalize)
    wall=perf_counter()-begin
    detail.pop('seconds')
    return dict(wall=wall,non_normalize_cpu=wall-sum(x['wall'] for x in measures),normalization=measures,
                pixel_sha256=stamp(views.contiguous().numpy().tobytes()),
                physical_pts_sha256=stamp(json.dumps(dict(pts=detail['pts_seconds'],
                    phases=[{k:p[k] for k in ('offset','brackets','weights')} for p in detail['phases']]),sort_keys=True).encode()),
                timing_trace_sha256=stamp(json.dumps(detail,sort_keys=True).encode()))


def case(rows, args, workers):
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(lambda row:track(row, **args),rows))
    return dict(wall=perf_counter()-start, result=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit')
    a=p.parse_args(); cfg=json.loads(a.config.read_text()); e2=a.config.with_name(cfg['e2_config']); e=json.loads(e2.read_text())
    timing=Path(cfg['pilot_timing']); qa=Path(cfg['qualification']); rows=read_jsonl(timing)
    if file_hash(timing)!=cfg['pilot_timing_sha256'] or file_hash(e2)!=cfg['e2_config_sha256']:
        raise ValueError('Unexpected pilot timing or config hash')
    torch.set_num_threads(2)
    anchors=defaultdict(list)
    for r in rows:
        if 'error' not in r: anchors[r['ancestor_id']].append(r['sample_id'])
    if len(anchors)!=60 or any(len(g)!=3 for g in anchors.values()): raise ValueError('Need 60 complete pilot ancestors')
    chosen=random.Random(cfg['selection_seed']).sample(sorted(anchors),cfg['ancestors'])
    q={r['sample_id']:r for r in read_jsonl(qa) if r['split']=='development_test' and r.get('eligible')}
    inputs=[q[i] for key in chosen for i in anchors[key]]
    a.output.mkdir(parents=True,exist_ok=False); cache=a.output/'rgb'; cache.mkdir()
    ffmpeg=subprocess.check_output(['ffmpeg','-version']); policy=stamp(ffmpeg + Path(normalize_pixels.__code__.co_filename).read_bytes())
    common=dict(offsets=[Fraction(x) for x in e['phase_seconds']],near=e['near_repeat_mae'])
    baseline1=case(inputs,common,1)
    baseline3=case(inputs,common,3)
    # Populate caches serially so shared content cannot have concurrent writes.
    populate=case(inputs,dict(common,cache=cache,write_cache=True,policy=policy),1)
    reuse=case(inputs,dict(common,cache=cache,policy=policy),3)
    reference=[(r['pixel_sha256'],r['timing_trace_sha256']) for r in baseline1['result']]
    matches=lambda c: all((r['pixel_sha256'],r['timing_trace_sha256'])==ref for r,ref in zip(c['result'],reference,strict=True))
    def compact(c):
        rows=c['result']; norms=[x for r in rows for x in r['normalization']]
        return dict(wall=c['wall'],physical_pts_identical=all(r['physical_pts_sha256']==s['physical_pts_sha256'] for r,s in zip(rows,baseline1['result'],strict=True)),
            native_and_bookkeeping_sum=sum(r['non_normalize_cpu'] for r in rows),
            normalize_sum=sum(x['wall'] for x in norms),encode_sum=sum(x.get('ffmpeg_encode',0) for x in norms),
            decode_sum=sum(x.get('ffmpeg_decode',0) for x in norms),cache_hits=sum(x.get('cache_hit',False) for x in norms),
            identical_to_serial=matches(c))
    paths=dict(serial=baseline1,parallel=baseline3,cache_write=populate,cache_read_parallel=reuse)
    write_json(a.output/'detail.json',paths)
    write_json(a.output/'summary.json',dict(code_commit=a.commit,config_sha256=file_hash(a.config),ancestors=len(chosen),
        clips=len(inputs),normalizer_fingerprint=policy,ffmpeg=ffmpeg.decode().splitlines()[0],pyav=av.__version__,
        paths={k:compact(c) for k,c in paths.items()},detail_sha256=file_hash(a.output/'detail.json')))


if __name__ == '__main__': main()
