"""Run exactly one new arm or one frozen replay inside the public GPU wrapper."""
import argparse
import os
from pathlib import Path
import shutil
import sys
from time import monotonic

import numpy as np
import torch

from core import CACHE, PROJECT, SUMMARY, read, report, require, sha
from a3_cohort import locked


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path);p.add_argument('commit');p.add_argument('seed',type=int);p.add_argument('arm');p.add_argument('mode',choices=('frozen','full','interrupt','resume','uninterrupted'));a=p.parse_args()
    start=monotonic(); c=read(a.config); dest=PROJECT/c['run']; csha=sha(a.config)
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and a.seed in c['seeds'],'GPU wrapper or seed mismatch')
    cohort=read(dest/'cohort.json'); require(cohort['config_sha256']==csha and cohort['remaining_exact_cross_groups']==0,'Independent cohort gate missing')
    ids=locked(c); require(sha(CACHE)==c['views']['exact']['sha256'] and sha(SUMMARY)==c['cohort']['summary_sha256'],'Source identity changed')
    source=PROJECT/('incoming/r016_overnight_20261213_v1-'+c['cohort']['frozen_commit'])/'research-code/snn_mast_baseline'
    require(all(sha(source/n)==h for n,h in c['source_manifest'].items()),'Frozen training source differs')
    sys.path.insert(1,str(source)); import a3_kernel as k
    from p08_learning import score
    from model import validate_atan_backward
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    exact=torch.load(CACHE,map_location='cpu',weights_only=True,mmap=True); rows=exact['rows']
    orig='i1'+a.arm[2:]; backend='triton' if orig.endswith('d1') else 'torch'
    validate_atan_backward(backend,'cuda')
    s=read(SUMMARY); rec=s['matrix'][str(a.seed)][orig]['checkpoints']['918']; stamp=PROJECT/s['run']/'curves'/f'seed{a.seed}'/orig/'update918'
    require(sha(stamp/'scores.npz')==rec['scores_sha256'] and sha(stamp/'checkpoint.pt')==rec['checkpoint_sha256'] and rec['config_sha256']==c['original_config_sha256'] and rec['atan_backward']==backend,'Frozen arm hash differs')
    io=monotonic()-start; free=shutil.disk_usage(dest).free; require(free>4*1024**3,'Low disk space: stop and report')
    if a.mode=='frozen':
        require(a.seed==101 and a.arm==orig,'Only seed 101 frozen replay')
        path=dest/f'frozen-{orig}.json'
        if path.exists():
            x=read(path);require(x['config_sha256']==csha and x['scores_sha256']==rec['scores_sha256'] and x['pass'],'Frozen replay identity');return
        m=k.make_scoring_model(orig,exact,c['scale'],atan_backward=backend).cuda().eval(); m.load_state_dict(torch.load(stamp/'checkpoint.pt',weights_only=True,map_location='cpu')['model'])
        ix=lambda name:torch.tensor([i for i,r in enumerate(rows) if r['split']==name]); dev=ix('development_test'); cal=ix('calibration'); g=monotonic()
        with np.load(stamp/'scores.npz',allow_pickle=False) as f:
            require(np.array_equal(dev.numpy(),f['dev_indices']) and len(cal)==400,'Frozen original indices')
            u=score(orig,m,exact['residual'],cal)[0].numpy();v=score(orig,m,exact['residual'],dev,rates=True)[0].numpy()
            e=[float(abs(f['calibration']-u).max()),float(abs(f['exact']-v).max())];cuts={a:t['threshold'] for a,t in rec['thresholds'].items()}
            require(max(e)<=1e-5 and all(np.array_equal(u>cut,f['calibration']>cut) and np.array_equal(v>cut,f['exact']>cut) for cut in cuts.values()),'Old replay score/decision mismatch')
        report(path,{'pass':True,'config_sha256':csha,'arm':orig,'cal_rows':len(cal),'full_replay_rows':len(dev),'max_abs':e,'zero_decision_changes':True,'scores_sha256':rec['scores_sha256'],'gpu_seconds':monotonic()-g,'io_setup_s':io,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'free_bytes':free}); return
    require(a.arm in c['arms'] and (a.mode=='full' or a.seed==101 and a.arm=='i0d1'),'Wrong new arm mode')
    key=dict(run=c['run'],config_sha256=csha,code_commit=a.commit,cache_sha256=c['views']['exact']['sha256'],torch_version=str(torch.__version__),seed=a.seed,arm=a.arm,atan_backward=backend,expected_initial_sha256=rec['initial_sha256'],protocol='paired' if a.mode=='full' else 'resume_probe')
    if a.mode=='full':
        folder=dest/'curves'/f'seed{a.seed}'/a.arm
        if a.seed==101 and not (folder/'complete.json').exists():
            torch.manual_seed(a.seed)
            m=k.make_scoring_model(a.arm,exact,c['scale'],atan_backward=backend).cuda().eval()
            x=exact['residual'][ids[:8]].cuda(); order=torch.tensor([0,1,4,7,3,6,2,5],device='cuda'); undo=torch.argsort(order); seen=[]; native=m.read_gate_statistics
            from unittest.mock import patch
            def capture(g): seen.append(g);return native(g)
            with torch.inference_mode(),patch.object(m,'read_gate_statistics',capture): m.temporal_features(x);m.temporal_features(x[:,order])
            delta=(seen[0]-seen[1][:,undo]).abs().max().item();require(delta<=1e-5,'Stateless pre-EMA path is not equivariant')
            control=dest/f'equivariant-{a.arm}.json'
            if not control.exists(): report(control,dict(max_delta=delta,n=8,pre_ema=True))
            del seen,m,x;torch.cuda.empty_cache()
        k.arm_run(c,exact,folder,key,marks=[918],stop=918,dev_ids=ids)
        r=read(folder/'update918/receipt.json'); done=read(folder/'complete.json'); state=read(folder/'progress.json')['plan']; train=torch.tensor([i for i,x in enumerate(rows) if x['split']=='train']); groups=list(k.cursor(c,train,a.seed))
        old=torch.load(stamp/'checkpoint.pt',weights_only=True,map_location='cpu')
        original=read(stamp/'receipt.json')
        require(all(original[k]==rec[k] for k in ('checkpoint_sha256','scores_sha256','initial_sha256','next_lr','visits')) and old['initial_sha256']==rec['initial_sha256'], 'Original checkpoint and raw receipt disagree')
        require([(h['update'],h['lr']) for h in original['history']]==[(h['update'],h['lr']) for h in r['history']], 'Original learning-rate history differs')
        require(old['sampler']==torch.load(folder/'update918/checkpoint.pt',weights_only=True,map_location='cpu')['sampler'] and k.tensor_sha(groups[0][-1])==r['first_step']['batch_sha256']==original['first_step']['batch_sha256']==old['first_step']['batch_sha256'] and r['next_lr']==rec['next_lr'] and r['visits']==rec['visits'] and r['tau_inactive'],'Frozen schedule, sampler or activation contract changed')
        old_plan=dict(full_updates=len(groups), train_order_sha256=k.tensor_sha(torch.cat([x[-1] for x in groups[:918]])),next_batch_sha256=k.tensor_sha(groups[918][-1]))
        require(all(state[k]==v for k,v in old_plan.items()) and len(groups)==3230 and state['per_epoch']==323 and done['next']['sha256']==old_plan['next_batch_sha256'],'Sampler timeline differs')
        path=folder/'audit.json'
        if not path.exists(): report(path,dict(pass_=True,config_sha256=csha,receipt_sha256=sha(folder/'update918/receipt.json'),tau_inactive=r['tau_inactive'],plan=state,initial_sha256=r['initial_sha256'],next_lr=r['next_lr'],uuid=os.environ['CUDA_VISIBLE_DEVICES'],free_bytes=free,io_setup_s=io,wall_s=monotonic()-start))
    else:
        folder=dest/'smoke'/('resumed' if a.mode!='uninterrupted' else 'uninterrupted')
        k.arm_run(c,exact,folder,key,marks=[918],stop=4 if a.mode=='interrupt' else 8,dev_ids=ids,reload_test=True)


if __name__=='__main__': main()
