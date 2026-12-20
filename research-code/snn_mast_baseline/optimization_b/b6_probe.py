"""Extract both frozen probe inputs and fit CPU heads before held-out scoring."""

from pathlib import Path
import sys
from time import perf_counter

from b3_data import atomic, report
from b3_train import digest_state, new_model, old_config
from b4_protocol import context as b4_context
from b5_data import load_scores
from b6_data import HEADS, cells, context, free_space, ids_hash, load_inputs, name
from p08_learning import score
from readout import CACHE, fit, predict, read_json, require, sha
import numpy as np
import torch
from torch.nn.functional import linear


def write_npz(path, arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays))


def artifact(folder, stage, key, input_sha):
    receipt = read_json(folder/f'{stage}.json')
    require(all(receipt[k]==v for k,v in key.items()) and receipt['input_sha256']==input_sha and
            receipt['data_sha256']==sha(folder/f'{stage}.npz') and receipt['cell']==folder.name,
            f'B6 stage identity: {folder.name}/{stage}')
    return receipt


@torch.inference_mode()
def tapped(model, data, ids, micro_batch=8):
    seen = {}
    shapes = set()

    def gate_input(_, args):
        require('P' not in seen and len(args)==1, 'Gate hook count')
        tokens = args[0]
        require(tokens.ndim==4 and tuple(tokens.shape[1:])==(8,196,256), 'Unexpected pre-gate token shape')
        seen['P'] = tokens.detach().mean(dim=(1,2))
        shapes.add(tuple(tokens.shape[1:]))

    def head_input(_, args):
        require('Z' not in seen and len(args)==1 and args[0].shape[-1]==256, 'Auxiliary hook shape or count')
        seen['Z'] = args[0].detach()

    handles = [model.gate.register_forward_pre_hook(gate_input),
               model.auxiliary_head.register_forward_pre_hook(head_input)]
    collected = {head: [] for head in HEADS}
    linear_delta = 0.
    try:
        for batch in torch.as_tensor(ids).split(micro_batch):
            seen.clear()
            temporal, _ = model.temporal_features(data[batch].cuda())
            logits = model.auxiliary_head(temporal).flatten()
            require(seen.keys()=={'P','Z'} and seen['P'].shape==seen['Z'].shape==(len(batch),256)
                    and torch.equal(seen['Z'],temporal), 'Paired taps must come from the same inference')
            reconstructed = linear(seen['Z'],model.auxiliary_head.weight,model.auxiliary_head.bias).flatten()
            linear_delta = max(linear_delta, float((logits-reconstructed).abs().max()))
            collected['O'].append(logits.cpu().numpy())
            for head in ('P','Z'):
                collected[head].append(seen[head].cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    arrays = {head: np.concatenate(parts) for head,parts in collected.items()}
    require(all(np.isfinite(a).all() for a in arrays.values()), 'Nonfinite frozen activations')
    require(shapes=={(8,196,256)}, 'No accepted pre-gate tensor')
    return arrays, linear_delta


def identity_fit(folder, key, source_sha, row_info):
    trained = artifact(folder,'train',key,source_sha)
    sealed = artifact(folder,'fit',key,source_sha)
    require(trained['train_sha256']==sealed['train_sha256']==row_info['train_sha256'] and
            sealed['training_feature_sha256']==trained['data_sha256']
            and set(sealed['heads'])=={'P','Z'}, 'Sealed fit has the wrong training input')
    return sealed


def extract(root, cfg, key, cell, split):
    started = perf_counter()
    require(torch.__version__=='2.8.0+cu128', 'Frozen Torch runtime')
    source = load_inputs(root,key)
    source_sha = sha(root/'inputs.json')
    folder = root/'models'/name(cell)
    record = source['models'][folder.name]
    if split=='heldout':
        sealed = identity_fit(folder,key,source_sha,record)
        fit_sha = sealed['data_sha256']
    else:
        fit_sha = None
    seed, direction, arm = cell
    prior = Path(cfg['read_only']['input_run'])
    b4, b4key = b4_context(prior)
    old = prior/'models'/folder.name
    endpoint = read_json(old/'complete.json')
    require(sha(old/'latest.pt')==record['checkpoint_sha256'] and
            sha(old/'scores.npz')==record['scores_sha256'], 'Frozen checkpoint and scores identity')
    frozen = torch.load(CACHE,weights_only=True,map_location='cpu',mmap=True)
    state = torch.load(old/'latest.pt',weights_only=True,map_location='cpu')
    expected = dict(**b4key,seed=seed,direction=direction,arm=arm,regime='D',
                    **{k:endpoint[k] for k in ('order','view_order','lr','short_sha256','backend')})
    require(state['identity']==expected and state['step']==cfg['step'] and state['visits']==cfg['visits'],
            'Frozen endpoint checkpoint identity')
    torch.cuda.reset_peak_memory_stats()
    model = new_model(b4,old_config(prior,b4),frozen,seed,arm)
    model.load_state_dict(state['model'],strict=True)
    model.eval().requires_grad_(False)
    del state
    before = digest_state(model)
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters())
            and len(model.blocks)==8 and model.readout=='ema', 'Expected frozen eight-block EMA model')
    data = frozen['residual']
    require(data.dtype==torch.float32 and tuple(data.shape[1:])==(8,7,14,14), 'Frozen original tensor shape')
    extraction_started = perf_counter()
    evidence = {}
    payload = {}
    if split=='train':
        train = np.asarray(record['train'])
        require(ids_hash(train)==record['train_sha256'] and
                [frozen['rows'][i]['label'] for i in train]==record['labels'] and
                all(frozen['rows'][i]['split']=='train' for i in train), 'Train-only frozen row digest')
        payload, delta = tapped(model,data,train,cfg['inference_micro_batch'])
        payload['indices'] = train
        evidence['train_sha256'] = record['train_sha256']
        evidence['z_linear_max_delta'] = delta
        require(delta==0., 'Z reconstruction on training input')
    else:
        dev,cal = (np.asarray(source[k]) for k in ('dev','cal'))
        reference = load_scores(old/'scores.npz',dev,cal)
        payload.update(dev_indices=dev,cal_indices=cal)
        for label,ids,baseline in [('cal',cal,reference['calibration']),('dev',dev,reference['original'])]:
            unhooked = score(arm,model,data,torch.as_tensor(ids))[0].numpy()
            current,z_delta = tapped(model,data,ids,cfg['inference_micro_batch'])
            hook_delta = float(np.max(np.abs(current['O']-unhooked)))
            original_delta = float(np.max(np.abs(current['O']-baseline)))
            flips = sum(int(np.count_nonzero((current['O']>cut)!=(baseline>cut))) for cut in record['cutoffs'])
            require(z_delta==hook_delta==0. and original_delta<=cfg['replay_logit_max_abs_diff'] and
                    flips==cfg['threshold_flips_allowed'], f'O replay acceptance: {folder.name}/{label}')
            evidence[label] = dict(z_linear_max_delta=z_delta,hook_max_delta=hook_delta,
                                   b4_max_delta=original_delta,threshold_flips=flips)
            # Preserve the B4 original cutoff and exact original logits through an accepted replay.
            payload[f'O_{label}'] = baseline
            for head in ('P','Z'):
                payload[f'{head}_{label}'] = current[head]
    require(digest_state(model)==before, 'Weights or normalization buffers changed in eval')
    require(not (folder/f'{split}.json').exists(), 'Stage already sealed')
    path = folder/f'{split}.npz'
    write_npz(path,payload)
    report(folder/f'{split}.json',dict(**key,cell=folder.name,input_sha256=source_sha,data_sha256=sha(path),
           checkpoint_sha256=record['checkpoint_sha256'],fit_sha256=fit_sha,model_state_sha256=before,
           gate_tokens=['batch',8,196,256],probe_outputs=['batch',256],auxiliary_output=['batch',1],
           io_seconds=extraction_started-started, seconds=perf_counter()-started,
           peak_gpu_bytes=torch.cuda.max_memory_allocated(),free_bytes=free_space(root,cfg), **evidence))


def fit_heads(root, cfg, key, cell):
    source = load_inputs(root,key)
    source_sha = sha(root/'inputs.json')
    folder = root/'models'/name(cell)
    record = source['models'][folder.name]
    train = artifact(folder,'train',key,source_sha)
    require(train['train_sha256']==record['train_sha256'] and not (folder/'heldout.json').exists()
            and not (folder/'fit.json').exists(), 'Fit must precede held-out extraction and be sealed once')
    labels = np.asarray(record['labels'],dtype=bool)
    require(len(labels)==798 and int(labels.sum())==399, 'Training label counts')
    params, evidence = {}, {}
    with np.load(folder/'train.npz',allow_pickle=False) as data:
        require(np.array_equal(data['indices'],record['train']) and
                ids_hash(data['indices'])==record['train_sha256'], 'Fit row rule')
        for head in ('P','Z'):
            matrix = data[head].astype(np.float64)
            require(matrix.shape==(798,256) and np.isfinite(matrix).all(), 'Training design')
            model, info = fit(matrix,labels,cfg)
            for field,values in zip(('keep','mean','scale','coefficients'),model,strict=True):
                params[f'{head}_{field}'] = values
            evidence[head] = {**info,'effective_dim':int(model[0].sum())}
    path = folder/'fit.npz'
    write_npz(path,params)
    report(folder/'fit.json',dict(**key,cell=folder.name,input_sha256=source_sha,data_sha256=sha(path),
        training_feature_sha256=train['data_sha256'],train_sha256=record['train_sha256'],heads=evidence))


def score_heads(root, cfg, key, cell):
    source = load_inputs(root,key)
    source_sha = sha(root/'inputs.json')
    folder = root/'models'/name(cell)
    record = source['models'][folder.name]
    sealed = identity_fit(folder,key,source_sha,record)
    held = artifact(folder,'heldout',key,source_sha)
    require(held['fit_sha256']==sealed['data_sha256'] and not (folder/'scores.json').exists(), 'Held-out fit identity')
    payload, cutoffs = {}, {}
    with np.load(folder/'fit.npz',allow_pickle=False) as fit_data, np.load(folder/'heldout.npz',allow_pickle=False) as data:
        require(all(np.array_equal(data[f'{tag}_indices'],source[tag]) for tag in ('dev','cal')), 'Scoring row identity')
        payload.update(dev_indices=data['dev_indices'],cal_indices=data['cal_indices'])
        models = {head:tuple(fit_data[f'{head}_{f}'] for f in ('keep','mean','scale','coefficients'))
                  for head in ('P','Z')}
        for head in HEADS:
            matrix = data[f'{head}_cal']
            cal = matrix if head=='O' else predict(models[head],matrix.astype(np.float64))
            require(cal.shape==(400,) and np.isfinite(cal).all(), 'Calibration distribution')
            payload[f'{head}_cal'] = cal
            cutoffs[head] = {alpha:float(np.sort(cal)[-rank]) for alpha,rank in cfg['strict_greater_ranks'].items()}
        require(list(cutoffs['O'].values())==record['cutoffs'], 'Archived O cutoff')
        cutoff_path = folder/'cutoffs.json'
        cutoff_record = dict(**key,cell=folder.name,fit_sha256=sealed['data_sha256'],
                             heldout_sha256=held['data_sha256'],cal_rows_sha256=ids_hash(source['cal']),
                             cutoffs=cutoffs)
        if cutoff_path.is_file():
            require(read_json(cutoff_path)==cutoff_record, 'Previously frozen cutoffs changed')
        else:
            report(cutoff_path,cutoff_record)
        for head in HEADS:
            matrix = data[f'{head}_dev']
            dev = matrix if head=='O' else predict(models[head],matrix.astype(np.float64))
            require(dev.shape==(2979,) and np.isfinite(dev).all(), 'Development score distribution')
            payload[f'{head}_dev'] = dev
    path = folder/'scores.npz'
    write_npz(path,payload)
    report(folder/'scores.json',dict(**key,cell=folder.name,input_sha256=source_sha,data_sha256=sha(path),
        fit_sha256=sealed['data_sha256'],heldout_sha256=held['data_sha256'],cutoffs_sha256=sha(cutoff_path),cutoffs=cutoffs))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    root,stage = Path(sys.argv[1]),sys.argv[2]
    cell = (int(sys.argv[3]),*sys.argv[4:])
    cfg,key = context(root)
    require(cell in set(cells(cfg)), 'Unregistered cell')
    if stage in ('train','heldout'):
        extract(root,cfg,key,cell,stage)
    else:
        {'fit':fit_heads,'scores':score_heads}[stage](root,cfg,key,cell)
