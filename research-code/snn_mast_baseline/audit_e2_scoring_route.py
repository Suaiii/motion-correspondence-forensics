"""Isolate E2 historical scoring differences at fixed archived feature values."""
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from e2_phase import load_models
from p08_followup import inputs, write_json
from p08_learning import predict
from run import digest


@contextmanager
def numerics(mat, conv):
    saved = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = mat
        torch.backends.cudnn.allow_tf32 = conv
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


def measure(model, arm, x):
    return torch.cat([predict(arm,model,b.cuda())[0].cpu() for b in x.split(8)]).numpy()


def fmt(name, x):
    return dict(name=name,cpu_stride=x.stride(),cuda_stride=x[:8].cuda().stride(),cpu_contiguous=x.is_contiguous())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit')
    a=p.parse_args(); c=json.loads(a.config.read_text()); ep=a.config.with_name(c['e2_config']); e=json.loads(ep.read_text()); started=perf_counter()
    if digest(ep)!=c['e2_config_sha256'] or digest(Path(c['pilot_scores']))!=c['pilot_scores_sha256']:
        raise ValueError('Unexpected fixed input')
    torch.manual_seed(c['selection_seed']); torch.set_num_threads(2)
    with Path(e['gpu_lock']).open('r+') as lock, np.load(c['pilot_scores']) as old:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exact, prior=inputs(e); del prior
        arms=load_models(e,exact); i=old['indices']; x=exact['residual'][i]
        if len(i)!=180 or any(exact['rows'][j]['split']!='development_test' for j in i): raise ValueError('Unexpected pilot inputs')
        # Original E2 aggregated six rows at a time, then selected one of two interleaved views.
        duplicate = torch.cat([pair for block in x.split(3) for pair in [block.repeat_interleave(2,dim=0)]])
        reference_views = duplicate.unflatten(0,(-1,2))
        ex = reference_views[:,0]
        # Preserve channels-last stride across time and video if the convolution path selects it.
        cl = x.flatten(0,1).contiguous(memory_format=torch.channels_last).unflatten(0,(len(x),8))
        cases=[('contiguous',x,False,True),('interleaved',ex,False,True),('score_matmul_tf32',ex,True,True),
               ('score_conv_fp32',ex,False,False),('score_both_tf32',cl,True,True),('channels_last',cl,False,True)]
        if any(not torch.equal(x,v) for _,v,_,_ in cases): raise ValueError('Changed scoring values')
        metrics={}
        with torch.inference_mode():
            for name,v,m,k in cases:
                metrics[name]=dict(layout=fmt(name,v),matmul_tf32=m,cudnn_tf32=k,heads={})
                with numerics(m,k):
                    for seed, heads in arms.items():
                        metrics[name]['heads'][str(seed)]={}
                        for label in ('i1d1','i1d0'):
                            model=heads[label][0]; result=measure(model,label,v); scores=old[f'{seed}_{label}']
                            diff=abs(result-scores[:,0]); delta=abs(result-scores[:,1])
                            metrics[name]['heads'][str(seed)][label]=dict(max_vs_archive=float(diff.max()),max_vs_pilot=float(delta.max()),
                                rms_vs_archive=float(np.sqrt(np.mean(diff**2))),rms_vs_pilot=float(np.sqrt(np.mean(delta**2))))
        a.output.mkdir(parents=True,exist_ok=False)
        write_json(a.output/'summary.json',dict(code_commit=a.commit,config_sha256=digest(a.config),clips=len(x),
            seconds=perf_counter()-started,conditions=metrics))


if __name__ == '__main__': main()
