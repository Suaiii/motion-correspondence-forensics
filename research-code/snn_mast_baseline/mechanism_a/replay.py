"""Replay one frozen A-line pair under the external shared GPU wrapper."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import shutil
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from core import CACHE, HELPER, PATHS, PROJECT, ROOT, ROLES, SUMMARY, atomic, order_for, read, report, require, role, sha


def delta(a, b):
    require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), 'Nonfinite forward output')
    return (a-b).abs().max().item()


def gather(x, order):
    return x[torch.arange(len(x), device=x.device)[:, None], order]


def capture(model, feature, native):
    g = []
    def hook(x):
        g.append(x)
        return native(x)
    with patch.object(model, 'read_gate_statistics', hook):
        t, _ = model.temporal_features(feature)
    require(len(g) == 1, 'Missing pre-EMA capture')
    return model.auxiliary_head(t).flatten(), g[0]


def control(model, x, g, order, cfg):
    native = model.read_gate_statistics
    def logits(z):
        return model.auxiliary_head(native(z)).flatten()
    ref, ref_gate = capture(model, x, native)
    ident = torch.arange(x.shape[1], device=x.device).expand(len(x), -1)
    raw, gx = capture(model, gather(x, ident), native)
    scores = [logits(g), logits(gather(g, ident)), logits(gather(gx, ident)), raw]
    scores_max = max(delta(ref, z) for z in scores)
    gate_max = max(delta(ref_gate, g), delta(ref_gate, gx))
    def reset(z):
        threshold = model.log_threshold.exp().clamp(.05, 10)[None,None,:,None,None,None]
        return model.activate(z / threshold)
    with patch.object(model, 'input_dynamics', reset):
        zero, baseline = capture(model, x, native)
        g_max = l_max = 0.
        for p in order:
            _, pg = capture(model, gather(x, p), native)
            h = gather(pg, torch.argsort(p, dim=1))
            g_max = max(g_max, delta(h, baseline))
            l_max = max(l_max, delta(logits(h), zero))
    worst = dict(identity_score=scores_max, identity_gate=gate_max, stateless_gate=g_max, stateless_score=l_max, identity_rows=len(x))
    require(max(scores_max,l_max)<=cfg['score_atol'] and max(gate_max,g_max)<=cfg['gate_atol'], f'Software control mismatch: {worst}')
    return worst


@torch.inference_mode()
def run(config, seed, dest, code):
    began = monotonic(); c = read(config)
    require(seed in c['seeds'] and bool(os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')), 'Must use the shared gpu-exec')
    require(dest.parent.resolve() == (ROOT/'mech_a'/c['run_id']).resolve(), 'Wrong A output directory')
    require(shutil.disk_usage(dest.parent).free > 2*1024**3, 'Low disk space: stop and report')
    require(sha(HELPER)==c['helper_sha256'] and sha(SUMMARY)==c['summary_sha256'] and sha(CACHE)==c['cache_sha256'], 'Frozen source mismatch')
    summary=read(SUMMARY); require(summary['paired_seeds']==c['seeds'] and summary['code_commit']==c['frozen_commit'], 'Frozen model matrix differs')
    source=PROJECT/('incoming/r016_overnight_20261213_v1-'+c['frozen_commit'])/'research-code/snn_mast_baseline'
    require(sha(source/'model.py')==c['model_sha256'] and sha(source/'train_temporal.py')==c['train_temporal_sha256'], 'Frozen modules differ')
    sys.path.insert(0,str(source))
    from train_temporal import make_scoring_model
    torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=False
    exact=torch.load(CACHE,map_location='cpu',weights_only=True,mmap=True); rows=exact['rows']
    idx=np.array([i for i,r in enumerate(rows) if r['split']==c['split']]); dev=[rows[i] for i in idx]
    ancestry={}
    for r in rows: ancestry.setdefault(r['ancestor_id'],set()).add(r['split'])
    require(all(len(v)==1 for v in ancestry.values()) and Counter(r['split'] for r in rows)=={'train':1197,'calibration':400,c['split']:3000},'Cache split isolation')
    require(len({r['sample_id'] for r in rows})==len(rows),'Cache identity duplicates')
    groups={}
    for r in dev:
        require(r['label']==int(role(r)!='real'),'Label mismatch')
        groups.setdefault(r['ancestor_id'],[]).append(role(r))
    require(len(groups)==c['ancestors'] and all(set(v)==set(ROLES) and len(v)==3 for v in groups.values()),'Wrong role/ancestor cells')
    order=np.array([order_for(r['sample_id'],c['permutation_salt'],c['permutations']) for r in dev],dtype=np.int64).transpose(1,0,2).copy()
    require(np.all(np.take_along_axis(order,np.argsort(order,axis=-1),axis=-1)==np.arange(8)), 'Inverse permutation fails')
    key=dict(seed=seed,code_commit=code,config_sha256=sha(config),summary_sha256=c['summary_sha256'],cache_sha256=c['cache_sha256'],
             permutation_sha256=hashlib.sha256(order.astype('<i8',copy=False).tobytes()).hexdigest(),
             ordered_sample_sha256=hashlib.sha256(''.join(r['sample_id']+'\n' for r in dev).encode()).hexdigest(),n=len(dev))
    if (dest/'ready.json').exists():
        done=read(dest/'ready.json')
        require(all(done[k]==v for k,v in key.items()) and sha(dest/'scores.npz')==done['scores_sha256'],'Existing replay differs')
        return
    dest.mkdir(exist_ok=True)
    details={}; arrays={}; io=monotonic()-began
    for arm in c['arms']:
        s=monotonic(); rec=summary['matrix'][str(seed)][arm]['checkpoints'][str(c['step'])]
        stamp=PROJECT/summary['run']/'curves'/f'seed{seed}'/arm/'update918'
        expected=dict(script=c['helper_sha256'],summary=c['summary_sha256'],cache=c['cache_sha256'],checkpoint=rec['checkpoint_sha256'],scores=rec['scores_sha256'],seed=seed,arm=arm,split=c['split'],step=918,view='original',mask_seed=20261213,n=len(idx))
        shared=ROOT/'shared'/f'{seed}-{arm}-918-{c["split"]}'
        ready=read(shared/'ready.json'); features=shared/'features.npz'
        require(ready['key']==expected and sha(features)==ready['sha256'] and 0<=ready['details']['max_abs_delta']<=c['score_atol'], 'Shared original contract differs')
        with np.load(features,allow_pickle=False) as f:
            require(np.array_equal(f['indices'],idx) and f['G'].shape==(len(idx),8,3) and f['logits'].shape==(len(idx),) and
                    all(f[k].shape==(len(idx),8,4) for k in ('quadrants','control')) and f['mask'].shape==(4,49),'Shared layout differs')
            g, original=f['G'],f['logits']
        require(sha(stamp/'scores.npz')==expected['scores'] and sha(stamp/'checkpoint.pt')==expected['checkpoint'],'Archive changed')
        with np.load(stamp/'scores.npz',allow_pickle=False) as f:
            require(np.array_equal(f['dev_indices'],idx),'Frozen score row order')
            frozen, cal=f['exact'],f['calibration']
        cuts={k:v['threshold'] for k,v in rec['thresholds'].items()}
        require(set(cuts)=={'0.01','0.05'} and np.isfinite(cal).all() and len(cal)==400 and all(float(np.sort(cal)[int(np.ceil((1-float(k))*400))-1])==v for k,v in cuts.items()),'Archived calibration threshold changed')
        state=torch.load(stamp/'checkpoint.pt',map_location='cpu',weights_only=True)['model']; io+=monotonic()-s
        torch.cuda.reset_peak_memory_stats(); s=monotonic()
        model=make_scoring_model(arm,exact,2.,atan_backward=rec['atan_backward']).eval().cuda()
        model.load_state_dict(state)
        require(model.integrate and not model.dense_reference and model.readout=='ema' and len(model.blocks)==8 and not any(m.training for m in model.modules()),'Expected frozen frame-local trunk')
        outputs=[]; controls=[]
        for pos in range(0,len(idx),c['batch']):
            sl=slice(pos,pos+c['batch']); x=exact['residual'][idx[sl]].cuda(); current=torch.from_numpy(g[sl]).cuda()
            perms=torch.from_numpy(order[:,sl]).cuda()
            def logits(v): return model.auxiliary_head(model.read_gate_statistics(v)).flatten()
            if pos//c['batch']<c['control_batches'] and seed==c['seeds'][0]: controls.append(control(model,x,current,perms,c))
            o=logits(current)
            views=[]
            for p in perms:
                j,pg=capture(model,gather(x,p),model.read_gate_statistics)
                views.append(torch.stack((o,logits(gather(current,p)),logits(gather(pg,torch.argsort(p,dim=1))),j)))
            outputs.append(torch.stack(views).cpu().numpy())
        y=np.concatenate(outputs,axis=-1); gpu=monotonic()-s
        require(np.isfinite(y).all() and np.isfinite(original).all() and np.isfinite(frozen).all(),'Nonfinite replay or reference')
        o=y[0,0]; diff=float(np.max(np.abs(o-frozen))); dshared=float(np.max(np.abs(o-original)))
        require(diff<=c['score_atol'] and dshared<=c['score_atol'] and np.array_equal(y[:,0],np.repeat(o[None],len(y),axis=0)),'O regression failed')
        require(all(np.array_equal(o>v,frozen>v) and np.array_equal(original>v,frozen>v) for v in cuts.values()),'Original threshold decisions changed')
        details[arm]=dict(shared_sha256=ready['sha256'],checkpoint_sha256=expected['checkpoint'],original_scores_sha256=expected['scores'],
                          comparison_max=diff,shared_max=dshared,zero_frozen_decision_changes=True,thresholds=cuts,
                          controls=controls,gpu_seconds=gpu,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        arrays[arm]=y
        del model,state; torch.cuda.empty_cache()
    atomic(dest/'scores.npz',lambda f: np.savez_compressed(f,indices=idx,**arrays))
    report(dest/'ready.json',dict(**key,arms=details,paths=PATHS,uuid=os.environ['CUDA_VISIBLE_DEVICES'],scores_sha256=sha(dest/'scores.npz'),
                                  io_setup_seconds=io,elapsed_seconds=monotonic()-began,free_bytes=shutil.disk_usage(dest).free))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('seed',type=int);p.add_argument('dest',type=Path);p.add_argument('code'); a=p.parse_args()
    run(a.config,a.seed,a.dest,a.code)
