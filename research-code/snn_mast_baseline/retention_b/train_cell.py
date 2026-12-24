"""One locked, resumable original-view model. No threshold or score can enter the sampler."""

from collections import Counter
import os
import sys
from time import perf_counter

from retention import (CELLS, CONDITIONS, RUN, context, digest_stream, disk, load_data, read_json,
                       require, schedule_for, sha)
import numpy as np
import torch

from b3_data import atomic, report, tensor_sha
from b3_train import digest_state, new_model
from b4_train import reload_checkpoint
from b11_loss import backward
from p08_learning import predict, score


def stream():
    return digest_stream([torch.get_rng_state(), *torch.cuda.get_rng_state_all()])


def evaluate(model, arm, original, cal, dev):
    model.eval()
    scores = [score(arm, model, original, torch.as_tensor(ids), rates=False)[0].numpy() for ids in (cal, dev)]
    return scores, [float(np.sort(scores[0])[-rank]) for rank in (21, 5)]


def run(name, cfg, prior, stamp):
    started = perf_counter()
    require(name in CELLS, 'Unregistered endpoint')
    seed, source, arm, label = name.split('-')
    seed = int(seed)
    method, guard = CONDITIONS[label]
    folder = RUN/'models'/name
    folder.mkdir(exist_ok=True)
    checkpoint = folder/'latest.pt'
    require(not (folder/'complete.json').exists(), 'Already completed')
    gate = read_json(RUN/'input.json')
    require(all(gate[key] == value for key, value in stamp.items()) and (RUN/'gpu-test.json').is_file(), 'Gates')
    base, recipe, frozen, _, _, cal, dev = load_data(cfg, prior)
    batches, lrs, plan = schedule_for(base, recipe, frozen['rows'], seed, source)
    require(plan == gate['schedules'][f'{seed}-{source}'], 'Batch plan drift')
    labels = torch.tensor([row['label'] for row in frozen['rows']], dtype=torch.float32)
    original = frozen['residual']
    torch.cuda.reset_peak_memory_stats()
    model = new_model(base, recipe, frozen, seed, arm)
    require(len(model.blocks) == 8 and model.integrate and model.discrete == (arm == 'i1d1')
            and model.readout == 'ema' and model.block_scale == 2., 'Backbone contract')
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'])
    identity = dict(**stamp, name=name, seed=seed, source=source, arm=arm, regime=label, method=method, guard=guard,
                    input_sha256=sha(RUN/'input.json'), initial=digest_state(model), initial_rng=stream(), **plan)
    if label != 'D':
        anchor = read_json(RUN/'models'/f'{seed}-{source}-{arm}-D'/'complete.json')
        require(all(anchor[key] == identity[key] for key in identity if key not in ('name','regime','method','guard')),
                'Unpaired initialization or schedule')
    device = next(model.parameters()).device
    visits = step = micro = 0
    selected = Counter()
    train_seconds = checkpoint_seconds = 0.
    passes = []
    resumed = []

    def restore():
        state = reload_checkpoint(checkpoint, identity, batches, (), lrs, model, optimizer, scheduler)
        require(state['model_hash'] == digest_state(model) and state['rng_hash'] == stream()
                and state['scheduler'] == scheduler.state_dict(), 'Model, scheduler or stream recovery')
        require(len(optimizer.state) == len(state['optimizer']['state']) and all(
            torch.equal(value.cpu(), state['optimizer']['state'][index][field])
            for index, group in optimizer.state_dict()['state'].items() for field, value in group.items()),
            'Optimizer recovery')
        return state

    if checkpoint.exists():
        state = restore()
        visits, step, micro = state['visits'], state['step'], state['micro']
        selected.update(state['selected'])
        train_seconds = state['train_seconds']
        checkpoint_seconds = state['checkpoint_seconds']
        passes = state['passes']
        resumed = state['resumed'] + [step]
        del state
        if step == 4 and not (folder/'restart.json').exists():
            report(folder/'restart.json', dict(**identity, step=step, sha256=sha(checkpoint), rng=stream()))
    preparation = perf_counter()-started
    model.train()

    def forward(clips):
        return predict(arm, model, clips, rates=True)[0]

    section = perf_counter()
    for step in range(step+1, len(batches)+1):
        batch = batches[step-1]
        require(optimizer.param_groups[0]['lr'] == lrs[step-1], 'Learning rate changed')
        optimizer.zero_grad(set_to_none=True)
        terms = backward(model, forward, original[batch].to(device), labels[batch], method, guard=guard)
        require(len(terms.positions) == (0 if method == 'D' else 2), 'Selection budget')
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        visits += len(batch)
        micro += (len(batch)+7)//8
        selected.update(batch[terms.positions].tolist())
        if step in plan['boundaries']:
            scheduler.step()
        if step not in (4, 612) and step % cfg['checkpoint_every']:
            continue
        torch.cuda.synchronize()
        train_seconds += perf_counter()-section
        saving = perf_counter()
        bn = int(model.fusion[1].num_batches_tracked)
        require(bn == micro and sum(selected.values()) == (0 if method == 'D' else 2*step), 'BN / supervision')
        if not guard:
            require(float(terms.guard) == 0., 'Guard was enabled')
        passes.append(dict(step=step, visits=visits, micro=micro, rng=stream(), free=disk(),
                           losses=[float(value) for value in terms[:4]]))
        state = dict(identity=identity, step=step, visits=visits, micro=micro, next_view=None,
                     next_batch=tensor_sha(batches[step]) if step < len(batches) else None,
                     model=model.state_dict(), model_hash=digest_state(model), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     rng_hash=stream(), selected=dict(selected), train_seconds=train_seconds,
                     checkpoint_seconds=checkpoint_seconds, passes=passes, resumed=resumed)
        atomic(checkpoint, lambda output: torch.save(state, output))
        del state
        if step == cfg['restart_step']:
            restored = restore()
            require(restored['step'] == 4 and restored['selected'] == dict(selected), 'Step four restart')
            del restored
            report(folder/'restart.json', dict(**identity, step=step, sha256=sha(checkpoint), rng=stream()))
        checkpoint_seconds += perf_counter()-saving
        print(name, step, visits, 'rate', round(visits/train_seconds, 2), 'free', passes[-1]['free'], flush=True)
        section = perf_counter()
    require(step == 612 and visits == 38560 and micro == 4832 and (folder/'restart.json').exists(), 'Budget')
    require([entry['step'] for entry in passes] == [4, 100, 200, 300, 400, 500, 600, 612], 'Checkpoint ledger')
    if label != 'D':
        require([entry['rng'] for entry in passes] == anchor['rng_history'], 'Paired RNG drift')
    inference = perf_counter()
    primary, thresholds = evaluate(model, arm, original, cal, dev)
    seconds = perf_counter()-inference
    repeat = perf_counter()
    restore()
    duplicate, new_thresholds = evaluate(model, arm, original, cal, dev)
    replay_seconds = perf_counter()-repeat
    difference = max(float(np.max(np.abs(left-right))) for left, right in zip(primary, duplicate))
    flips = sum(int(np.count_nonzero((left > cut) != (right > updated)))
                for cut, updated in zip(thresholds, new_thresholds) for left, right in zip(primary, duplicate))
    require(difference <= 1e-5 and not flips and thresholds == new_thresholds, 'Prediction recovery')
    output = folder/'scores.npz'
    atomic(output, lambda stream: np.savez_compressed(stream, cal_indices=cal, dev_indices=dev,
                                                      calibration=primary[0], original=primary[1]))
    report(folder/'trace.json', passes)
    report(folder/'complete.json', dict(**identity, steps=step, visits=visits, train_forward_micro=2*micro,
           extra_forward_micro=micro, bn_updates=int(model.fusion[1].num_batches_tracked), rng_history=[
               entry['rng'] for entry in passes], selected=sum(selected.values()), selected_unique=len(selected),
           selected_top10=sum(sorted(selected.values())[-10:]), resumed=resumed, restart_step=4,
           thresholds=thresholds, max_abs_delta=difference, flips=flips, prepare_seconds=preparation,
           train_seconds=train_seconds, checkpoint_seconds=checkpoint_seconds, inference_seconds=seconds,
           replay_seconds=replay_seconds, visits_per_second=visits/train_seconds, inference_rate=(len(cal)+len(dev))/seconds,
           peak_bytes=torch.cuda.max_memory_allocated(), service_seconds=perf_counter()-started, free=disk(),
           files={file:sha(folder/file) for file in ('scores.npz','latest.pt','restart.json','trace.json')}))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and torch.cuda.device_count() == 1
            and torch.__version__ == '2.8.0+cu128', 'Public GPU lease / runtime')
    config, inputs, identity = context()
    if sys.argv[1] == 'synthetic':
        from test_retention import synthetic
        report(RUN/'gpu-test.json', dict(**identity, **synthetic(torch.device('cuda'))))
    else:
        run(sys.argv[1], config, inputs, identity)
