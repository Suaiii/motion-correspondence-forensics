"""Measure single-factor throughput changes and compare matched update numerics."""
import copy
import gc
import json
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from p08_followup import write_json
from train_temporal import make_scoring_model


def groups(train, seed):
    rng = torch.Generator().manual_seed(seed)
    while True:
        yield from train[torch.randperm(len(train), generator=rng)].split(64)


def sensor():
    return subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,power.draw',
                             '--format=csv,noheader,nounits', '-lms', '200'], stdout=subprocess.PIPE, text=True)


def run_case(spec, config, data, labels, train, initial):
    model = make_scoring_model('i1d1', data, config['scale']).cuda()
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.01)
    mapping = None
    residual = data['residual']
    if spec['resident']:
        mapping = torch.full((len(labels),), -1, dtype=torch.long)
        mapping[train] = torch.arange(len(train))
        residual, labels = residual[train].cuda(), labels[train].cuda()
    micro = spec['micro']
    mixed = spec['precision'] == 'bf16'
    sync = torch.cuda.synchronize

    def step(indices, *, profile=False, capture=False):
        optimizer.zero_grad(set_to_none=True)
        elapsed = dict(transfer=0., forward=0., backward=0., optimizer=0.)
        logits, rates, membrane, surrogate, losses = [], [], [], [], []
        activation = model.activate
        input_dynamics = model.input_dynamics
        if capture:
            def observe_activation(value):
                output = activation(value)
                if len(membrane) < 8:
                    membrane.append(value.detach().float().cpu())
                    output.register_hook(lambda g: surrogate.append(g.detach().float().cpu()))
                    value.register_hook(lambda g: surrogate.append(g.detach().float().cpu()))
                return output

            def observe_dynamics(projected):
                membrane.clear()
                model.activate = observe_activation
                try:
                    return input_dynamics(projected)
                finally:
                    model.activate = activation
            model.input_dynamics = observe_dynamics
        membranes = []
        for rows in indices.split(micro):
            if profile: sync()
            t0 = perf_counter()
            if mapping is not None:
                rows = mapping[rows].cuda()
            x, y = residual[rows].cuda(), labels[rows].cuda()
            if profile:
                sync(); elapsed['transfer'] += perf_counter() - t0
            t0 = perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mixed):
                temporal, diagnostics = model.temporal_features(x, block_rates=True)
                output = model.auxiliary_head(temporal).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(output, y, reduction='sum') / len(indices)
            if profile:
                sync(); elapsed['forward'] += perf_counter() - t0
            t0 = perf_counter()
            loss.backward()
            if profile:
                sync(); elapsed['backward'] += perf_counter() - t0
            losses.append(loss.detach())
            if capture:
                logits.append(output.detach().float().cpu())
                rates.append(diagnostics['block_nonzero'].detach().cpu())
                membranes.append(torch.stack(membrane, dim=1))
        t0 = perf_counter()
        if capture:
            model.input_dynamics = input_dynamics
            gradients = torch.cat([p.grad.detach().float().flatten().cpu() for p in model.parameters() if p.grad is not None])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=False)
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite gradient')
        optimizer.step()
        if profile:
            sync(); elapsed['optimizer'] += perf_counter() - t0
        loss_sum = torch.stack(losses).sum()
        if not torch.isfinite(loss_sum):
            raise FloatingPointError('nonfinite loss')
        if capture:
            bn = model.fusion[1]
            return dict(logits=torch.cat(logits), block=torch.cat(rates).mean(0), gradient=gradients,
                        membrane=torch.cat(membranes), surrogate=torch.cat([v.flatten() for v in surrogate]),
                        bn_mean=bn.running_mean.detach().cpu(), bn_var=bn.running_var.detach().cpu(),
                        bn_batches=bn.num_batches_tracked.item(), loss=loss_sum.item())
        return elapsed

    # Same first update for numeric comparison, followed by fresh matched timing intervals.
    rng = groups(train, config['seeds'][0]); captured = step(next(rng), capture=True)
    for _ in range(config['benchmark']['warmup']): step(next(rng))
    sync(); torch.cuda.reset_peak_memory_stats()
    sample = sensor()
    timings, counts = [], []
    try:
        for _ in range(config['benchmark']['repeats']):
            for _ in range(config['benchmark']['updates_per_repeat']):
                batch = next(rng)
                sync(); start = perf_counter(); step(batch); sync()
                timings.append(perf_counter() - start); counts.append(len(batch))
    finally:
        sample.terminate()
        readings, _ = sample.communicate(timeout=5)
    utilisation, power = [], []
    for line in readings.splitlines():
        _, u, p = line.split(',')
        try: utilisation.append(float(u)); power.append(float(p))
        except ValueError: continue
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    profile = [step(next(rng), profile=True) for _ in range(config['benchmark']['profile_updates'])]
    totals = {k:sum(row[k] for row in profile) for k in profile[0]}
    for field, value in captured.items():
        if isinstance(value, torch.Tensor) and not value.isfinite().all():
            raise FloatingPointError(f'Nonfinite diagnostic: {field}')
    return dict(status='ok', videos_per_second=sum(counts)/sum(timings), timed_videos=sum(counts),
                update_seconds_median=float(np.median(timings)), update_seconds_p95=float(np.quantile(timings,.95)),
                timed_seconds=timings, power_gpu_mean_w=float(np.mean(power)) if power else None,
                gpu_utilization_mean=float(np.mean(utilisation)) if utilisation else None,
                sensor_samples=len(power), peak_allocated_bytes=peak, peak_reserved_bytes=reserved,
                profile_seconds=totals, profile_share={k:v/sum(totals.values()) for k,v in totals.items()}), captured


def benchmark(config, data, out, provenance):
    torch.manual_seed(config['seeds'][0]); torch.cuda.set_device(0)
    template = make_scoring_model('i1d1', data, config['scale'])
    initial = copy.deepcopy(template.state_dict())
    labels = torch.tensor([r['label'] for r in data['rows']], dtype=torch.float32)
    train = torch.tensor([i for i,r in enumerate(data['rows']) if r['split']=='train'])
    results, reference = [], None
    for spec in config['benchmark']['cases']:
        try:
            report, captured = run_case(spec, config, data, labels, train, initial)
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
            if reference is None: raise
            report, captured = dict(status='oom' if isinstance(exc, torch.cuda.OutOfMemoryError) else 'nonfinite',
                                    reason=str(exc)), None
        if captured is not None:
            if reference is None: reference = captured
            maximum = {k:float((captured[k] - reference[k]).abs().max())
                       for k in ('logits','block','gradient','membrane','bn_mean','bn_var')}
            maximum['loss'] = abs(captured['loss'] - reference['loss'])
            maximum['surrogate_rms_delta'] = abs(captured['surrogate'].square().mean().sqrt().item() -
                                                 reference['surrogate'].square().mean().sqrt().item())
            report.update(max_absolute_delta=maximum, first_loss=captured['loss'],
                          membrane_range=[captured['membrane'].min().item(),captured['membrane'].max().item()],
                          surrogate_grad_rms=captured['surrogate'].square().mean().sqrt().item(),
                          surrogate_grad_abs_max=captured['surrogate'].abs().max().item(),
                          first_block_nonzero=captured['block'].tolist(), bn_batches=captured['bn_batches'],
                          equivalent=all(maximum[k] <= v for k,v in config['benchmark']['absolute_tolerance'].items())
                          and captured['bn_batches'] == reference['bn_batches'])
        results.append(dict(**spec, **report)); print(json.dumps(results[-1]), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    baseline = results[0]['videos_per_second']
    eligible = [r for r in results[1:] if r.get('equivalent') and r['precision']=='fp32' and r['micro']==8
                and r['videos_per_second'] >= baseline * (1+config['benchmark']['min_speedup'])]
    selected = max(eligible, key=lambda r:r['videos_per_second'])['name'] if eligible else results[0]['name']
    write_json(out/'benchmark.json', dict(**provenance, cases=results, selected=selected))
