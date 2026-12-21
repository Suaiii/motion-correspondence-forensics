"""Replay one archived BCE endpoint or train one registered B9 arm."""

from collections import Counter
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

from b3_data import atomic, report, tensor_sha
from b3_train import digest_state, new_model
from b4_train import reload_checkpoint
from b9_common import batches_for, dataset, original_scores, setup
from b9_loss import backward, random_positions, WEIGHT
from p08_learning import predict, score
from readout import read_json, require, sha


def scored(arm, model, original, cal, dev):
    model.eval()
    return tuple(score(arm, model, original, torch.as_tensor(ids), rates=False)[0].numpy()
                 for ids in (cal, dev))


def compare(a, b, tolerance):
    thresholds = [np.sort(b[0])[-rank] for rank in (21,5)]
    delta = max(float(np.max(np.abs(x-y))) for x,y in zip(a,b,strict=True))
    flips = sum(int(np.count_nonzero((x>t)!=(y>t))) for x,y in zip(a,b,strict=True) for t in thresholds)
    for rank in (21,5):
        actual, expected = np.sort(a[0])[-rank], np.sort(b[0])[-rank]
        flips += int(np.count_nonzero((a[1]>actual)!=(b[1]>expected)))
    require(delta <= tolerance and flips == 0, f'Output replay {delta=} {flips=}')
    return dict(max_abs_delta=delta, flips=flips, thresholds=list(map(float, thresholds)))


def concentrations(selected, exposures):
    ordered = sorted(selected.values(), reverse=True)
    total = sum(ordered)
    return dict(selected=total, unique=len(ordered), available=len(exposures),
                max_selected=ordered[0], top1_fraction=ordered[0]/total,
                top10_fraction=sum(ordered[:10])/total, hhi=sum((n/total)**2 for n in ordered),
                max_selection_rate=max(n/exposures[i] for i,n in selected.items()))


def execute(root, seed, direction, arm, method, stage):
    started = perf_counter()
    settings, contract, refs, prior, key = setup(root)
    require(torch.__version__ == '2.8.0+cu128', 'B4 training runtime')
    require(seed in contract['seeds'] and direction in contract['train_sources']
            and arm in contract['arms'] and method in ('D','hard','random'), 'Unregistered cell')
    cfg, recipe, frozen, _, _, cal, dev = dataset(prior)
    original = frozen['residual']
    batches, lrs, plan, ref = batches_for(cfg, recipe, frozen, contract, refs, seed, direction, arm)
    torch.cuda.reset_peak_memory_stats()
    model = new_model(cfg, recipe, frozen, seed, arm)
    initial = digest_state(model)
    require(initial == ref['initial_sha256'], 'B4 initial parameters')
    name = f'{seed}-{direction}-{arm}-{method}'
    source_seconds = perf_counter()-started
    if method == 'D':
        reference = Path(prior['input_run'])/'models'/name
        require(sha(reference/'latest.pt') == ref['checkpoint_sha256'], 'B4 checkpoint changed')
        state = torch.load(reference/'latest.pt', map_location='cpu', weights_only=True)
        old = read_json(reference/'complete.json')
        require(state['step'] == contract['updates'] and state['visits'] == contract['visits']
                and all(state['identity'][k] == old[k] for k in state['identity']), 'B4 D checkpoint identity')
        model.load_state_dict(state['model'], strict=True)
        archived = original_scores(reference/'scores.npz',cal,dev)
        result = compare(scored(arm,model,original,cal,dev),archived,settings['replay_max_abs'])
        report(root/'replay'/f'{name}.json', dict(**key, **ref, **result, service_seconds=perf_counter()-started,
                                              peak_bytes=torch.cuda.max_memory_allocated()))
        return

    identity = dict(**key, name=name, regime=method, initial=initial, order=ref['order'], lr=ref['lr'],
                    baseline_checkpoint=ref['checkpoint_sha256'], weight=WEIGHT)
    folder = root/'models'/name
    folder.mkdir(parents=True, exist_ok=True)
    progress, output = folder/'latest.pt', folder/'scores.npz'
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'])
    labels = torch.tensor([r['label'] for r in frozen['rows']],dtype=torch.float32)
    table = [random_positions(labels[batch],seed,direction,step)
             for step,batch in enumerate(batches,1)]
    identity['random_table_sha256'] = tensor_sha(torch.cat(table))
    selected = Counter()
    step = visits = 0
    compute = train_service = checkpoint_io = 0.
    resume_step = None
    if progress.exists():
        state = reload_checkpoint(progress,identity,batches,None,lrs,model,optimizer,scheduler)
        step, visits = state['step'],state['visits']
        compute, checkpoint_io, train_service = (state[k] for k in ('compute','checkpoint_io','train_service'))
        require(state['next_selection'] == (tensor_sha(table[step]) if step<len(table) else None), 'Random table resume')
        selected.update(state['selected'])
        resume_step = state['resume_step'] or step
        del state
    if stage == 'first':
        require(seed == contract['seeds'][0] and step <= cfg['restart_step'], 'Unexpected seed 101 split')
    end = cfg['restart_step'] if stage == 'first' else len(batches)
    model.train()
    device = next(model.parameters()).device
    forward = lambda x: predict(arm,model,x,rates=True)[0]
    section = perf_counter()
    run_started = section
    for step in range(step+1,end+1):
        require(optimizer.param_groups[0]['lr'] == lrs[step-1], 'Learning-rate drift')
        batch = batches[step-1]
        optimizer.zero_grad(set_to_none=True)
        bce, rank, positions = backward(model,forward,original[batch].to(device),labels[batch],method,
                                        table[step-1] if method=='random' else None)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        visits += len(batch)
        selected.update(batch[positions].tolist())
        if step in plan['lr_boundaries']:
            scheduler.step()
        if step % cfg['checkpoint_every'] and step != end:
            continue
        torch.cuda.synchronize()
        compute += perf_counter()-section
        train_service += perf_counter()-run_started
        require(np.isfinite(float(bce+WEIGHT*rank)), 'Nonfinite loss')
        state = dict(identity=identity, step=step, visits=visits, next_view=None,
                     next_batch=tensor_sha(batches[step]) if step<len(batches) else None,
                     next_selection=tensor_sha(table[step]) if step<len(table) else None,
                     model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     selected=dict(selected), checkpoint_io=checkpoint_io, compute=compute,
                     train_service=train_service, resume_step=resume_step)
        began = perf_counter()
        atomic(progress,lambda file: torch.save(state,file))
        checkpoint_io += perf_counter()-began
        print(name,step,visits,round(float(bce),6),round(float(rank),6),flush=True)
        section = run_started = perf_counter()
    if stage == 'first':
        report(folder/'first.json', dict(**identity, step=end, visits=visits, checkpoint_sha256=sha(progress),
                                         service_seconds=perf_counter()-started,
                                         peak_bytes=torch.cuda.max_memory_allocated()))
        return
    require(visits == contract['visits'] and sum(selected.values()) == 2*len(batches), 'Training budget/selection')
    require(seed != contract['seeds'][0] or resume_step == cfg['restart_step'], 'Missing seed 101 continuation')
    t = perf_counter()
    pred = scored(arm,model,original,cal,dev)
    reload_checkpoint(progress,identity,batches,None,lrs,model,optimizer,scheduler)
    replay = compare(scored(arm,model,original,cal,dev),pred,settings['replay_max_abs'])
    atomic(output,lambda file: np.savez_compressed(file,cal_indices=cal,dev_indices=dev,
                                                    calibration=pred[0],original=pred[1]))
    exposure = {i:n for i,n in plan['visits_by_row'].items() if labels[i] == 0}
    report(folder/'selection.json', {str(i):n for i,n in sorted(selected.items())})
    report(folder/'complete.json', dict(**identity, **replay, steps=len(batches), visits=visits, resume_step=resume_step,
        concentration=concentrations(selected,exposure), selection_sha256=sha(folder/'selection.json'),
        checkpoint_sha256=sha(progress), scores_sha256=sha(output),
        extra_forward_microbatches=sum((len(batch)+7)//8 for batch in batches),
        compute_seconds=compute, source_seconds=source_seconds, checkpoint_seconds=checkpoint_io,
        evaluation_seconds=perf_counter()-t, service_seconds=perf_counter()-started,
        visits_per_second=visits/compute, peak_bytes=torch.cuda.max_memory_allocated(),
        free_bytes=shutil.disk_usage(root).free))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    path, seed, *cell = sys.argv[1:]
    execute(Path(path), int(seed), *cell)
