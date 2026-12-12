"""Opt-in ATan fusion benchmark followed by matched 100-update replay if eligible."""
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch

from fast_multispike import backward
from model import Multispike
from p08_followup import inputs, write_json
from p08_learning import trajectory
from p08_throughput import run_case
from run import digest
from train_temporal import make_scoring_model


@contextmanager
def variant(candidate):
    original = Multispike.backward
    if candidate:
        Multispike.backward = staticmethod(backward)
    try:
        yield
    finally:
        Multispike.backward = staticmethod(original)


def compare_numeric(a,b,tolerance):
    delta={k:(a[k]-b[k]).abs().max().item() for k in ('logits','block','gradient','membrane','bn_mean','bn_var','surrogate')}
    delta['loss']=abs(a['loss']-b['loss'])
    return dict(max_absolute_delta=delta, bn_batches=[a['bn_batches'],b['bn_batches']],
                passed=all(v<=tolerance for v in delta.values()) and a['bn_batches']==b['bn_batches'])


def run(config, root, commit, config_sha):
    exact, prior=inputs(config)
    torch.manual_seed(17); torch.set_num_threads(2)
    initial=make_scoring_model('i1d1',exact,config['scale']).state_dict()
    train=torch.tensor([i for i,r in enumerate(exact['rows']) if r['split']=='train'])
    target=torch.tensor([r['label'] for r in exact['rows']],dtype=torch.float32)
    measurements={x:[] for x in ('original','fused')}; capture={}; phases=[]
    # A/B then B/A. Each call resets weights, optimizer and sampler.
    for name in ('original','fused','fused','original'):
        candidate=name=='fused'; torch.cuda.empty_cache()
        with variant(candidate):
            timer=perf_counter()
            report,current=run_case(dict(resident=False,micro=8,precision='fp32'),config,exact,target,train,initial)
            phases.append(dict(name=name,seconds=perf_counter()-timer))
        measurements[name].append(report); capture.setdefault(name,current)
    x=capture['original']; y=capture['fused']
    def pooled(name):
        reports=measurements[name]
        times=[t for r in reports for t in r['timed_seconds']]
        return dict(videos_per_second=sum(r['timed_videos'] for r in reports)/sum(times),median=float(np.median(times)),
            p95=float(np.quantile(times,.95)),peak_allocated=max(r['peak_allocated_bytes'] for r in reports),
            peak_reserved=max(r['peak_reserved_bytes'] for r in reports))
    a,b=map(pooled,('original','fused')); speedup=b['videos_per_second']/a['videos_per_second']-1
    numeric=compare_numeric(x,y,config['absolute_tolerance'])
    result=dict(code_commit=commit,config_sha256=config_sha,numeric=numeric,raw=measurements,phases=phases,
                original=a,fused=b,speedup=speedup,passes_timing=bool(speedup>=config['min_speed_up'] and
                    all(f['videos_per_second']>=o['videos_per_second']*(1+config['min_speed_up'])
                        for o,f in zip(measurements['original'],measurements['fused']))))
    write_json(root/'ab_timing.json',result)
    if not (numeric['passed'] and result['passes_timing']):
        return
    replay=dict(config,checkpoints=[100],arms=['i1d1'])
    for name in ('original','fused'):
        run_root=root/name
        with variant(name=='fused'):
            trajectory(replay,exact,prior,run_root,17,'i1d1',False,
                       dict(code_commit=commit,config_sha256=config_sha))
    paths=[root/name/'curves/seed17/i1d1/update100' for name in ('original','fused')]
    rec=[json.loads((p/'receipt.json').read_text()) for p in paths]
    arrays=[np.load(p/'scores.npz') for p in paths]
    if not np.array_equal(arrays[0]['dev_indices'],arrays[1]['dev_indices']): raise ValueError('different eval identities')
    delta={k:float(np.max(abs(arrays[0][k]-arrays[1][k]))) for k in ('exact','calibration','prior','shuffled')}
    trace_gap=max(abs(r['loss']-s['loss']) for r,s in zip(rec[0]['history'],rec[1]['history']))
    macro_gap=abs(rec[0]['old_100_step_check']['new_macro']-rec[1]['old_100_step_check']['new_macro'])
    training=[r['training_seconds'] for r in rec]
    cold_overhead=max(0,phases[1]['seconds']-phases[2]['seconds'])
    savings={str(n):n*(training[0]-training[1])/100-cold_overhead for n in (918,3060)}
    write_json(root/'replay.json',dict(receipts=rec,max_logit_delta=delta,loss_trace_max=trace_gap,
        macro_abs_delta=macro_gap,train_only_seconds=training,cold_overhead_upper_estimate_seconds=cold_overhead,
        forecast_net_saved_seconds=savings,adopt=bool(macro_gap<=.0005 and max(delta.values())<=config['trajectory_logit_tolerance']
            and trace_gap<=config['trajectory_loss_tolerance'] and all(s>0 for s in savings.values()))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); a=p.parse_args()
    c=json.loads(a.config.read_text())
    with Path(c['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        a.output.mkdir(parents=True,exist_ok=False)
        run(c,a.output,a.commit,digest(a.config))


if __name__=='__main__': main()
