"""Reconstruct archived and E2 paths around the same frozen development clips."""
import argparse
from collections import defaultdict
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from audit_r016_cache_alignment import role
from cache_native_pairs import interpolate_grid, normalize_pixels
from e2_phase import load_models, reextract
from features import encode, load_backbone
from p08_followup import inputs, write_json
from p08_learning import predict
from run import digest
from summarize_r016_cache_fix import frozen_cut

HEADS = ('i1d1', 'i1d0')


def stats(a, b):
    if a.shape != b.shape:
        raise RuntimeError(f'incompatible comparison: {a.shape} != {b.shape}')
    changed = (a != b).to(torch.float32).mean().item()
    if not changed:
        return dict(max=0., mae=0., changed=0.)
    delta = (a.float() - b.float()).abs()
    return dict(max=delta.max().item(), mae=delta.mean().item(), changed=changed)


def hook_pixels(trace):
    def record(pts, rgb):
        trace[str(pts)] = (rgb.shape, hashlib.sha256(rgb.tobytes()).hexdigest())
    return record


def sample_positions(archive, models, config):
    n = len(archive['indices'])
    ranked, flipped, counts = set(), set(), {}
    for seed, arms in models.items():
        counts[str(seed)] = {}
        for arm in HEADS:
            _, cal, _, _, _ = arms[arm]
            path = archive[f'{seed}_{arm}']
            diff = abs(path[:, 1] - path[:, 0]); threshold = frozen_cut(cal, .05)
            did_flip = (path[:, 1] > threshold) != (path[:, 0] > threshold)
            ranked.update(np.argsort(-diff, kind='stable')[:config['extremes_per_seed_arm']].tolist())
            flipped.update(np.flatnonzero(did_flip).tolist())
            counts[str(seed)][arm] = dict(flips=int(did_flip.sum()), max_logit_delta=float(diff.max()))
    rand = np.random.default_rng(config['selection_seed'])
    pool = sorted(set(range(n)) - ranked - flipped)
    control = set(rand.choice(pool, size=config['random_controls'], replace=False).tolist())
    return sorted(ranked | flipped | control), counts, dict(top_delta=len(ranked), flipped=len(flipped), controls=len(control))


@torch.inference_mode()
def extract_context(backbone, pack, slot):
    patch_tokens = []
    def capture(_module, _args, output):
        patch_tokens.append(output.last_hidden_state.unflatten(0, (len(pack), 8))[slot, :, 1:].cpu())
    hook = backbone.vision_model.register_forward_hook(capture)
    try:
        encoded = encode(backbone, torch.stack(pack).cuda())
    finally:
        hook.remove()
    return {'patch': patch_tokens[0], **{k:v[slot].cpu() for k,v in encoded.items()}}


def feature_diffs(a, b):
    out = {k: stats(a[k],b[k]) for k in a.keys() & b.keys()}
    out['pixel5'] = stats(a['residual'][:, :5],b['residual'][:, :5])
    out['trajectory2'] = stats(a['residual'][:, 5:],b['residual'][:, 5:])
    return out


def score_one(arm, model, pack, slot):
    score, _ = predict(arm, model, pack.cuda())
    return score[slot].item()


@torch.inference_mode()
def model_trace(model, x):
    trace, activations = {}, []
    original = model.activate
    def activate(value):
        output = original(value)
        activations.append((value.detach().cpu(), output.detach().cpu()))
        return output
    def capture(name):
        def record(_module, _args, output):
            trace[name] = (output[0] if isinstance(output, tuple) else output).detach().cpu()
        return record
    layers = dict(projected=model.channel_norm, fusion=model.fusion,
                  **{f'block{i+1}':layer for i,layer in enumerate(model.blocks)})
    hooks = [module.register_forward_hook(capture(name)) for name,module in layers.items()]
    try:
        with patch.object(model, 'activate', activate):
            temporal, _ = model.temporal_features(x.cuda().unsqueeze(0))
            trace['readout'] = temporal.cpu()
            trace['logit'] = model.auxiliary_head(temporal).cpu()
    finally:
        for hook in hooks: hook.remove()
    if len(activations) != 8 + 6 * len(model.blocks):
        raise RuntimeError(f'Unexpected activation trace length: {len(activations)}')
    trace['input_threshold_ratio'] = torch.stack([v for v,_ in activations[:8]])
    trace['input_activation'] = torch.stack([o for _,o in activations[:8]])
    for i in range(len(model.blocks)):
        block = activations[8+6*i:14+6*i]
        # Q/K/V/attention and the two MLP gates have different shapes.
        for phase, (v,o) in zip(('q','k','v','attn','mlp1','mlp2'),block):
            trace[f'block{i+1}_{phase}_pre'] = v
            trace[f'block{i+1}_{phase}_activation'] = o
    return trace


def summary(detail):
    buckets, results = defaultdict(list), {}
    def flatten(prefix, node):
        if isinstance(node, dict):
            for k,value in node.items(): flatten((*prefix,str(k)),value)
        elif isinstance(node, (int,float)) and not isinstance(node,bool):
            buckets[prefix].append(abs(node))
    for row in detail:
        flatten((), {k:v for k,v in row.items() if k not in ('index', 'role')})
    for path, values in sorted(buckets.items()):
        node = results
        for key in path[:-1]: node = node.setdefault(key,{})
        node[path[-1]] = dict(max=max(values),median=float(np.median(values)),nonzero=sum(v>0 for v in values),n=len(values))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('output',type=Path); p.add_argument('commit')
    args = p.parse_args(); cfg = json.loads(args.config.read_text()); e2_path=args.config.with_name(cfg['e2_config']); e2 = json.loads(e2_path.read_text())
    if digest(e2_path) != cfg['e2_config_sha256'] or digest(Path(cfg['pilot_scores'])) != cfg['pilot_scores_sha256']:
        raise ValueError('Unexpected E2 configuration or scores')
    torch.set_num_threads(2); torch.manual_seed(cfg['selection_seed'])
    started = perf_counter()
    with Path(e2['gpu_lock']).open('r+') as lock, torch.inference_mode(), np.load(cfg['pilot_scores']) as old:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache, prior = inputs(e2); del prior
        models = load_models(e2,cache)
        weights = Path(e2['xclip'])
        if digest(weights/'model.safetensors') != e2['xclip_sha256']: raise ValueError('Unexpected X-CLIP weights')
        backbone = load_backbone(weights,'cuda')
        chosen, counts, selection = sample_positions(old,models,cfg)
        rows = cache['rows']; pilot_ids = old['indices'].tolist()
        dev = [i for i,r in enumerate(rows) if r['split']=='development_test']; dev_slot = {k:i for i,k in enumerate(dev)}
        if not set(pilot_ids) <= dev_slot.keys() or len(set(pilot_ids)) != 180: raise ValueError('Unexpected pilot rows')
        qa = {}
        with Path(cfg['qualification']).open() as f:
            for line in f:
                r=json.loads(line)
                if r.get('eligible'): qa[r['sample_id']] = r
        groups = defaultdict(list)
        for i in pilot_ids: groups[rows[i]['ancestor_id']].append(i)
        # Recreate full original score batches around the selected rows (and the last partial batch).
        needed = set()
        for pos in chosen:
            start = pos//8*8
            needed.update(rows[i]['ancestor_id'] for i in pilot_ids[start:start+8])
        prepared, old_batches, new_batches, batch_seconds = {}, {}, {}, {}
        for key in needed:
            begin = perf_counter()
            mem = groups[key]
            for i in mem:
                row = rows[i]; ref = qa[row['sample_id']]; old_native,new_native,new_grid = {},{},{}
                for field in ('ancestor_id','path','expected_sha256'):
                    if ref[field]!=row[field]: raise ValueError(f'Qualification identity conflict: {field}')
                old_grid=interpolate_grid(ref,native_trace=hook_pixels(old_native)); old_rgb=normalize_pixels(old_grid)
                _, new_rgb=reextract(row,[Fraction(x) for x in e2['phase_seconds']],e2['near_repeat_mae'],
                    native_trace=hook_pixels(new_native),grid_trace=lambda k,v:new_grid.__setitem__(k,v))
                item = dict(old=old_rgb,sparse=old_rgb[ref['sparse_repeat_map']],new=new_rgb[0],shift=new_rgb[1],
                    native_rgb_mismatches=sum(value!=new_native.get(k) for k,value in old_native.items()),
                    native_pts_compared=len(old_native), pre_rgb=stats(torch.as_tensor(np.stack(old_grid)),torch.as_tensor(new_grid[Fraction(0)])),
                    normalized_rgb=stats(old_rgb,new_rgb[0]))
                prepared[i]=item
            old_batches[key] = [prepared[i][view] for i in sorted(mem,key=lambda i:role(rows[i])) for view in ('old','sparse')]
            new_batches[key] = [prepared[i][view] for i in mem for view in ('new','shift')]
            batch_seconds[key] = perf_counter()-begin
        new_features = {}
        for key in needed:
            mem=groups[key]
            new_batch=encode(backbone,torch.stack(new_batches[key]).cuda())
            for j,i in enumerate(mem): new_features[i]={k:v[j*2].cpu() for k,v in new_batch.items()}
        detail=[]
        for pos in chosen:
            i=pilot_ids[pos]; key=rows[i]['ancestor_id']; mem=groups[key]
            oslot=2*sorted(mem,key=lambda j:role(rows[j])).index(i); nslot=2*mem.index(i)
            ob, nb=old_batches[key],new_batches[key]
            previous=extract_context(backbone,ob,oslot); fresh=extract_context(backbone,nb,nslot)
            companions=ob.copy(); companions[(oslot+2)%6]=ob[oslot]; companions[oslot+1]=nb[nslot+1]
            sparse_to_phase=ob.copy()
            for j in mem: sparse_to_phase[2*sorted(mem,key=lambda k:role(rows[k])).index(j)+1]=prepared[j]['shift']
            permutation=ob.copy(); swap=(oslot+2)%6; permutation[swap],permutation[oslot]=permutation[oslot],permutation[swap]
            original_tf32=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=not original_tf32
                alternate=extract_context(backbone,ob,oslot)
            finally:
                torch.backends.cuda.matmul.allow_tf32=original_tf32
            pitem=prepared[i]
            encoded={
                'archived_vs_old':feature_diffs({k:cache[k][i] for k in previous if k!='patch'},previous),
                'old_vs_new':feature_diffs(previous,fresh),
                'same_target_other_video':feature_diffs(previous,extract_context(backbone,companions,oslot)),
                'same_target_shift_instead_of_sparse':feature_diffs(previous,extract_context(backbone,sparse_to_phase,oslot)),
                'same_content_position':feature_diffs(previous,extract_context(backbone,permutation,swap)),
                'same_target_batch1':feature_diffs(previous,extract_context(backbone,[ob[oslot]],0)),
                'same_batch_alternate_tf32':feature_diffs(previous,alternate),
            }
            logits, trace = {},{}
            q=dev_slot[i]; orig=dev[q//8*8:q//8*8+8]; pinned=q%8
            c=cache['residual'][orig]; seq=pilot_ids[pos//8*8:pos//8*8+8]; other=pos%8
            pair_arch_pilot=cache['residual'][seq]
            pair_new_pilot=torch.stack([new_features[j]['residual'] for j in seq])
            recalc=c.clone(); recalc[pinned]=previous['residual']
            inserted=c.clone(); inserted[pinned]=fresh['residual']
            for seed, arms in models.items():
                logits[str(seed)]={}
                for arm in HEADS:
                    model,cal,archived,_,_=arms[arm]; a,z=old[f'{seed}_{arm}'][pos,:2]
                    if archived[q]!=a: raise ValueError('Archived prediction differs from pilot receipt')
                    reference=score_one(arm,model,c,pinned)
                    original_meta=score_one(arm,model,pair_arch_pilot,other)
                    novel=score_one(arm,model,pair_new_pilot,other)
                    restored=score_one(arm,model,recalc,pinned)
                    pulse=score_one(arm,model,inserted,pinned)
                    solo=score_one(arm,model,c[pinned:pinned+1],0)
                    same_size=c.clone(); same_size[(pinned+1)%len(c)] = c[pinned]
                    different_companion=score_one(arm,model,same_size,pinned)
                    logits[str(seed)][arm]=dict(reproduce_archive=reference-float(a),reproduce_pilot=novel-float(z),
                        archived_tensor_change_scoring_batch=original_meta-reference, archived_tensor_score_solo=solo-reference,
                        archived_tensor_change_scoring_companion=different_companion-reference,
                        producer_features_with_archive_score_batch=restored-reference,
                        pilot_feature_only_with_archive_score_batch=pulse-reference,
                        rebuilt_pilot_same_batch_context=novel-pulse,
                        target_with_same_context_flip=int((reference>frozen_cut(cal,.05)) != (pulse>frozen_cut(cal,.05))))
                    if seed==e2['seeds'][0]:
                        v=model_trace(model,c[pinned]); w=model_trace(model,fresh['residual'])
                        trace[arm]={name:stats(value,w[name]) for name,value in v.items()}
            detail.append(dict(index=i,role=role(rows[i]),native_rgb_mismatches=pitem['native_rgb_mismatches'],
                native_pts_compared=pitem['native_pts_compared'],interpolation_rgb=pitem['pre_rgb'],
                normalized_rgb=pitem['normalized_rgb'],features=encoded,logits=logits,model_trace_seed17=trace))
        args.output.mkdir(parents=True,exist_ok=False)
        write_json(args.output/'detail.json',detail)
        write_json(args.output/'summary.json',dict(code_commit=args.commit,config_sha256=digest(args.config),
            historic_counts=counts,selection=selection,diagnostic_rows=len(chosen),reconstructed_ancestors=len(needed),
            elapsed_seconds=perf_counter()-started,decode_seconds=sum(batch_seconds.values()),torch_version=str(torch.__version__),
            settings=dict(gpu=torch.cuda.get_device_name(),matmul_precision=torch.get_float32_matmul_precision(),
                          matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32),
            detail_sha256=digest(args.output/'detail.json'),aggregate=summary(detail)))


if __name__ == '__main__': main()
