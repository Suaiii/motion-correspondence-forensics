"""Localize the reproducible E2 discrepancy between raw concat and per-clip stacking."""
import argparse
import fcntl
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_e2_replay import feature_diffs, model_trace, stats
from e2_phase import load_models, reextract
from features import encode, load_backbone
from p08_followup import inputs, write_json
from p08_learning import predict
from run import digest


def select(scores):
    blocks=set()
    for key in ('17_i1d1','29_i1d1','43_i1d1','29_i1d0'):
        a=scores[key]
        blocks.add(int(np.argmax(abs(a[:,0]-a[:,1])))//8)
    return sorted(blocks)


def encode_variant(backbone, pixels, pixels_cpu):
    patch=[]
    hook=backbone.vision_model.register_forward_hook(lambda m,a,o:patch.append(o.last_hidden_state[:,1:].cpu()))
    try:
        out=encode(backbone,pixels)
    finally:
        hook.remove()
    return dict(patch=patch[0].unflatten(0,(6,8)),**{k:v.cpu() for k,v in out.items()}),dict(
        rgb_cpu_stride=pixels_cpu.stride(),rgb_cuda_stride=pixels.stride(),
        flat_rgb_cuda_stride=pixels.flatten(0,1).stride(),
        flat_channels_last=pixels.flatten(0,1).is_contiguous(memory_format=torch.channels_last))


def per_head(model, arm, features):
    return predict(arm,model,features.cuda())[0].detach().cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); a=p.parse_args()
    c=json.loads(a.config.read_text()); q=a.config.with_name(c['e2_config']); cfg=json.loads(q.read_text()); t=perf_counter()
    if digest(q)!=c['e2_config_sha256'] or digest(Path(c['pilot_scores']))!=c['pilot_scores_sha256']:
        raise ValueError('registered inputs changed')
    torch.set_num_threads(2)
    with Path(cfg['gpu_lock']).open('r+') as lock, np.load(c['pilot_scores']) as old:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache, prior=inputs(cfg); del prior
        if digest(Path(cfg['xclip'])/'model.safetensors')!=cfg['xclip_sha256']: raise ValueError('wrong X-CLIP checkpoint')
        backbone=load_backbone(Path(cfg['xclip']),'cuda'); heads=load_models(cfg,cache)
        ids=old['indices'].tolist(); rows=cache['rows']; blocks=select(old)
        anchors=sorted({pos//3 for block in blocks for pos in range(block*8,min(block*8+8,len(ids)))})
        items={}; layouts={}; differences=[]
        for ix in anchors:
            group=ids[ix*3:ix*3+3]
            pair=[reextract(rows[i],[Fraction(x) for x in cfg['phase_seconds']],cfg['near_repeat_mae'])[1] for i in group]
            joined=torch.cat(pair)
            stacked=torch.stack([x for phases in pair for x in phases])
            forced=joined.flatten(0,1).contiguous(memory_format=torch.channels_last).unflatten(0,(6,8))
            if not (torch.equal(joined,stacked) and torch.equal(joined,forced)): raise RuntimeError('RGB enrichment changed values')
            modes={'original_concat':joined,'audit_stack':stacked,'forced_contiguous':joined.contiguous(),'forced_channels_last':forced}
            encoded={}
            for name,rgb in modes.items():
                encoded[name],layout=encode_variant(backbone,rgb.cuda(),rgb)
                if name in layouts and layouts[name]!=layout: raise RuntimeError(f'layout varied: {name}')
                layouts[name]=layout
            for j,i in enumerate(group):
                items[ix*3+j]={n:v['residual'][j*2] for n,v in encoded.items()}
                baseline={k:v[j*2] for k,v in encoded['original_concat'].items()}
                differences.append(dict(
                    concat_vs_stack=feature_diffs(baseline,{k:v[j*2] for k,v in encoded['audit_stack'].items()}),
                    concat_vs_contiguous=feature_diffs(baseline,{k:v[j*2] for k,v in encoded['forced_contiguous'].items()}),
                    concat_vs_channels_last=feature_diffs(baseline,{k:v[j*2] for k,v in encoded['forced_channels_last'].items()}),
                    archive_vs_concat=feature_diffs({k:cache[k][i] for k in baseline if k!='patch'},baseline)))
        scores={}
        with torch.inference_mode():
            for seed,suite in heads.items():
                scores[str(seed)]={}
                for arm in ('i1d1','i1d0'):
                    m=suite[arm][0]; historical=old[f'{seed}_{arm}']; logit={}
                    for mode in layouts:
                        deltas=[]
                        for B in blocks:
                            window=range(B*8,min(B*8+8,len(ids))); batch=torch.stack([items[pos][mode] for pos in window]); y=per_head(m,arm,batch)
                            deltas.extend(zip(abs(y-historical[window,0]),abs(y-historical[window,1])))
                        logit[mode]=dict(max_vs_archive=float(max(a for a,b in deltas)),max_vs_pilot=float(max(b for a,b in deltas)))
                    scores[str(seed)][arm]=logit
        pos=int(np.argmax(abs(old['17_i1d1'][:,0]-old['17_i1d1'][:,1]))); traces={}
        for arm in ('i1d1','i1d0'):
            model=heads[17][arm][0]; old_trace=model_trace(model,cache['residual'][ids[pos]]); new_trace=model_trace(model,items[pos]['original_concat'])
            traces[arm]={k:stats(v,new_trace[k]) for k,v in old_trace.items()}
        aggregate={k:{f:{field:max(x[k][f][field] for x in differences) for field in ('max','mae','changed')}
                       for f in differences[0][k]} for k in differences[0]}
        a.output.mkdir(parents=True,exist_ok=False)
        write_json(a.output/'summary.json',dict(code_commit=a.commit,config_sha256=digest(a.config),elapsed_seconds=perf_counter()-t,
            ancestors=len(anchors),score_batches=len(blocks),scored_clips=sum(min(8,len(ids)-b*8) for b in blocks),layouts=layouts,
            features=aggregate,logits=scores,largest_s17_logit_gap_trace=traces))


if __name__=='__main__': main()
