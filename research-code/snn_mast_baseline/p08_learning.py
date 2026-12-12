"""Matched P0.8 trajectories with resumable checkpoints and fixed-threshold scoring."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import auc
from p08_followup import identity, write_json
from run import digest
from train_temporal import make_scoring_model, statistic_features


GROUPS = ('HunyuanVideo', 'Wan2.1')


def get_features(arm, data):
    if arm == 'statistics':
        return statistic_features(data['residual'])
    return data['video'] if arm == 'semantic' else data['residual']


def predict(arm, model, features, rates=False):
    if arm in ('statistics', 'semantic'):
        return model(features).flatten(), None
    temporal, observed = model.temporal_features(features, block_rates=rates)
    return model.auxiliary_head(temporal).flatten(), observed.get('block_nonzero')


@torch.inference_mode()
def score(arm, model, data, indices, rates=False, order=None):
    outputs, activity = [], []
    for batch in indices.split(8):
        x = data[batch] if order is None else data[batch[:, None], order[batch]]
        if order is not None and arm == 'statistics':
            x = statistic_features(x)
        pred, block = predict(arm, model, x.cuda(), rates)
        outputs.append(pred.cpu())
        if block is not None:
            activity.append(block.cpu())
    results = torch.cat(outputs)
    if not results.isfinite().all():
        raise FloatingPointError('nonfinite inference')
    return results, torch.cat(activity).mean(0).tolist() if activity else None


def cursor(config, train, seed):
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(config['epochs']):
        for repeat in range(config['repeats_per_epoch']):
            order = train[torch.randperm(len(train), generator=generator)]
            for batch, group in enumerate(order.split(64)):
                yield epoch, repeat, batch, order, generator, group


def trajectory(config, exact, prior, root, seed, arm, resident, provenance):
    label = 'input_lif_ema' if arm == 'input_lif_ema' else arm
    depth = 0 if arm == 'input_lif_ema' else 8
    if depth == 0: arm = 'i1d1'
    dest = root / 'curves' / f'seed{seed}' / label
    dest.mkdir(parents=True, exist_ok=False)
    rows = exact['rows']
    labels = torch.tensor([r['label'] for r in rows], dtype=torch.float32)
    def indices(split):
        return torch.tensor([i for i,r in enumerate(rows) if r['split']==split])
    train, cal, dev = (indices(s) for s in ('train','calibration','development_test'))
    alt_lookup = {identity(row):i for i,row in enumerate(prior['rows'])}
    alt_dev = torch.tensor([alt_lookup[identity(rows[i])] for i in dev.tolist()])
    feature, alt = get_features(arm, exact), get_features(arm, prior)
    if resident:
        mapping = torch.full((len(rows),), -1, dtype=torch.long)
        mapping[train] = torch.arange(len(train))
        training_feature, training_label = feature[train].cuda(), labels[train].cuda()
    else:
        training_feature, training_label = feature, labels
    torch.manual_seed(seed)
    model = make_scoring_model(arm, exact, config['scale'], depth=depth,
                               atan_backward=provenance.get('atan_backward', 'torch')).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, config['epochs'])
    order_rng = torch.Generator().manual_seed(config['order_seed'])
    order = torch.cat((torch.zeros((len(rows),1), dtype=torch.long),
                       torch.rand((len(rows),7),generator=order_rng).argsort(1)+1),1)
    rates = depth > 0 and arm in ('i1d1','i1d0')
    block_sum = torch.zeros(depth, device='cuda') if rates else None
    cumulative_block = torch.zeros_like(block_sum) if rates else None
    visits, segment_visits = 0, 0
    checkpoints = config['checkpoints']
    groups_per_repeat = (len(train)+63)//64
    history, training_seconds = [], 0.
    first = {} if provenance.get('stage') == 'backend-smoke' else None
    def tensor_sha(tensor):
        return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    original_activate = model.activate if first is not None else None
    def capture(value):
        output = original_activate(value)
        first['pre_activation'].append(tensor_sha(value))
        first['activation'].append(tensor_sha(output))
        return output
    torch.cuda.synchronize(); start = perf_counter()
    for update, (epoch, repeat, batch_i, sample_order, rng, group) in enumerate(cursor(config, train, seed), 1):
        optim.zero_grad(set_to_none=True)
        losses = []
        for micro_i,micro in enumerate(group.split(8)):
            idx = mapping[micro].cuda() if resident else micro
            x, target = training_feature[idx].cuda(), training_label[idx].cuda()
            if first is not None and update == 1 and micro_i == 0:
                first.update(pre_activation=[], activation=[])
                with patch.object(model, 'activate', capture):
                    pred, activity = predict(arm,model,x,rates)
                first['logits'] = tensor_sha(pred)
            else:
                pred, activity = predict(arm,model,x,rates)
            if activity is not None:
                block_sum += activity.sum(0)
                cumulative_block += activity.sum(0)
                visits += len(micro)
                segment_visits += len(micro)
            loss = F.binary_cross_entropy_with_logits(pred,target,reduction='sum')/len(group)
            loss.backward()
            losses.append(loss.detach())
        if first is not None and update == 1:
            bn = model.fusion[1]
            first.update(gradient={name:tensor_sha(p.grad) for name,p in model.named_parameters() if p.grad is not None},
                         bn_mean=tensor_sha(bn.running_mean), bn_var=tensor_sha(bn.running_var),
                         bn_batches=bn.num_batches_tracked.item())
            torch.cuda.synchronize(); smoke_first_update_seconds = perf_counter()-start
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        if update == 1 or update % 100 == 0 or update in checkpoints:
            value = torch.stack(losses).sum().item()
            if not np.isfinite(value): raise FloatingPointError('nonfinite training loss')
            history.append(dict(update=update,loss=value,lr=optim.param_groups[0]['lr']))
            print(seed,label,history[-1],flush=True)
        if repeat == config['repeats_per_epoch']-1 and batch_i == groups_per_repeat-1:
            scheduler.step()
        if update not in checkpoints:
            continue
        torch.cuda.synchronize(); training_seconds += perf_counter()-start
        stamp = dest / f'update{update}'
        stamp.mkdir()
        state = dict(model=model.state_dict(), optimizer=optim.state_dict(), scheduler=scheduler.state_dict(),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), sampler_rng=rng.get_state(),
                     epoch=epoch, repeat=repeat, next_batch=batch_i+1, order=sample_order, update=update,
                     seed=seed, arm=label, cache_sha256=config['views']['exact']['sha256'])
        torch.save(state,stamp/'checkpoint.pt')
        # Check the stored cursor against the actual next sequence element before any scoring.
        replay = cursor(config,train,seed)
        for _ in range(update): next(replay)
        next_epoch,next_repeat,next_batch,next_order,next_rng,next_group = next(replay)
        saved = torch.load(stamp/'checkpoint.pt',map_location='cpu',weights_only=True)
        generator = torch.Generator().set_state(saved['sampler_rng'])
        expected = (saved['order'].split(64)[saved['next_batch']] if saved['next_batch']<groups_per_repeat
                    else train[torch.randperm(len(train),generator=generator)].split(64)[0])
        if not torch.equal(expected,next_group) or saved['update']!=update or not saved['optimizer']['state']:
            raise RuntimeError('checkpoint cursor could not reproduce next update')
        del saved, state, replay
        model.eval()
        tr, _ = score(arm,model,feature,train)
        ca, _ = score(arm,model,feature,cal)
        dv, evaluation_rates = score(arm,model,feature,dev,rates)
        previous, _ = score(arm,model,alt,alt_dev)
        shuffled = None
        if arm != 'semantic':
            shuffled, _ = score(arm,model,exact['residual'],dev,order=order)
        with (stamp/'scores.npz').open('xb') as stream:
            arrays = dict(calibration=ca.numpy(),exact=dv.numpy(),prior=previous.numpy(),dev_indices=dev.numpy())
            if shuffled is not None: arrays['shuffled']=shuffled.numpy()
            np.savez_compressed(stream,**arrays)
        train_labels=labels[train].bool()
        metadata=dict(**provenance,seed=seed,arm=label,update=update,train_auroc=auc(tr[~train_labels].tolist(),tr[train_labels].tolist()),
                      training_seconds=training_seconds,history=history,optimizer_next_lr=optim.param_groups[0]['lr'],
                      evaluation_block_nonzero=evaluation_rates,
                      training_block_nonzero=(block_sum/segment_visits).tolist() if rates else None,
                      cumulative_training_block_nonzero=(cumulative_block/visits).tolist() if rates else None,
                      sampled_training_rows=segment_visits if rates else None,
                      checkpoint_sha256=digest(stamp/'checkpoint.pt'),scores_sha256=digest(stamp/'scores.npz'))
        if first is not None:
            metadata.update(first_update=first, first_update_diagnostic_seconds=smoke_first_update_seconds,
                            training_videos=update*64, videos_per_second=update*64/training_seconds)
        if seed==17 and update==100 and label in config['arms']:
            metadata['old_100_step_check']=old_check(config,label,rows,dev,dv,model)
        write_json(stamp/'receipt.json',metadata)
        print('checkpoint',seed,label,update,round(training_seconds,2),flush=True)
        if rates: block_sum.zero_(); segment_visits=0
        model.train()
        torch.cuda.synchronize(); start=perf_counter()
        if update == checkpoints[-1]: break


def old_check(config, arm, rows, dev, scores, model):
    old=Path(config['old_run'])/'short'/arm
    oldmeta=json.loads(old.with_suffix('.json').read_text())
    if oldmeta['cache_sha256']!=config['views']['exact']['sha256'] or oldmeta['updates']!=100 or oldmeta['seed']!=17:
        raise ValueError('legacy 100-step receipt protocol mismatch')
    previous={r['sample_id']:r for r in map(json.loads,old.with_suffix('.jsonl').read_text().splitlines())}
    ordered=[previous[rows[i]['sample_id']] for i in dev.tolist()]
    if any(identity(a)!=identity(rows[i]) for a,i in zip(ordered,dev.tolist())):
        raise ValueError('legacy scores have a different identity')
    base=torch.tensor([row['logit'] for row in ordered]); y=[rows[i]['label'] for i in dev.tolist()]
    def macro(s):
        real=[float(s[i]) for i,label in enumerate(y) if not label]
        return sum(auc(real,[float(s[j]) for j,i in enumerate(dev.tolist()) if rows[i]['generator']==g]) for g in GROUPS)/2
    previous_weights=torch.load(old.with_suffix('.pt'),map_location='cpu',weights_only=True)
    max_weight=max((v.detach().cpu().double()-previous_weights[k].double()).abs().max().item()
                   for k,v in model.state_dict().items())
    result=dict(old_checkpoint_is_weights_only='optimizer' not in previous_weights,
                old_macro=macro(base),new_macro=macro(scores),
                max_prediction_delta=(scores-base).abs().max().item(),max_weight_delta=max_weight)
    if abs(result['new_macro']-result['old_macro'])>0.0005:
        raise ValueError(f'100-step replay outside registered tolerance: {result}')
    return result


def completed(root, seed, arm, checkpoints, config, atan_backward="torch"):
    dest=root/'curves'/f'seed{seed}'/arm
    if not dest.exists(): return False
    for step in checkpoints:
        stamp=dest/f'update{step}'
        receipt=json.loads((stamp/'receipt.json').read_text())
        if (receipt['config_sha256']!=config or receipt['update']!=step or
            receipt.get('atan_backward', 'torch') != atan_backward or
            receipt['checkpoint_sha256']!=digest(stamp/'checkpoint.pt') or
            receipt['scores_sha256']!=digest(stamp/'scores.npz')):
            raise ValueError(f'Existing artifact provenance mismatch: {stamp}')
    return True


def execute(stage,config,exact,prior,out,provenance):
    if stage=='summarize':
        from p08_analysis import summarize
        summarize(config,exact,out,provenance)
        return
    b=json.loads((out/'benchmark.json').read_text())
    if b['config_sha256']!=provenance['config_sha256']:
        raise ValueError('benchmark config mismatch')
    resident=b['selected']=='resident'
    if stage=='localize':
        from p08_analysis import summarize
        gate=json.loads((out/'curves_summary.json').read_text())
        if not gate['run_blockless']: raise ValueError('blockless localization not triggered')
        if not completed(out,17,'input_lif_ema',config['checkpoints'],provenance['config_sha256'],
                         provenance.get('atan_backward', 'torch')):
            trajectory(config,exact,prior,out,17,'input_lif_ema',resident,provenance)
        summarize(config,exact,out,provenance,localization=True)
        return
    for seed in config['seeds']:
        for arm in config['arms']:
            if not completed(out,seed,arm,config['checkpoints'],provenance['config_sha256'],
                         provenance.get('atan_backward', 'torch')):
                trajectory(config,exact,prior,out,seed,arm,resident,provenance)
    from p08_analysis import summarize
    result=summarize(config,exact,out,provenance)
    if result['run_blockless']:
        if not completed(out,17,'input_lif_ema',config['checkpoints'],provenance['config_sha256'],
                         provenance.get('atan_backward', 'torch')):
            trajectory(config,exact,prior,out,17,'input_lif_ema',resident,provenance)
        summarize(config,exact,out,provenance,localization=True)
