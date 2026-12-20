"""Run one registered B4 model and score both development views."""

from collections import Counter
from pathlib import Path
import shutil
import sys
from time import perf_counter

from b3_data import atomic, report, tensor_sha
from b3_train import digest_state, new_model, old_config, old_endpoint, verify_score
from b4_protocol import context, inputs, schedule
from p08_learning import predict, score
from readout import read_json, require, sha
import numpy as np
import torch
from torch.nn import functional as F


def model_dir(root, seed, direction, arm, regime):
    return root / 'models' / f'{seed}-{direction}-{arm}-{regime}'


def freeze_thresholds(calibration, cfg):
    require(len(calibration) == cfg['clean_calibration_real'], 'Calibration size')
    return [float(np.sort(calibration)[-rank]) for rank in cfg['threshold_ranks']]


def reload_checkpoint(path, identity, batches, flags, lrs, model, optimizer, scheduler):
    state = torch.load(path, map_location='cpu', weights_only=True)
    step = state['step']
    require(state['identity'] == identity and 0 < step <= len(batches) and
            state['visits'] == sum(map(len, batches[:step])), 'Checkpoint identity or visits')
    expected = tensor_sha(batches[step]) if step < len(batches) else None
    expected_view = tensor_sha(flags[step]) if step < len(flags) and identity['regime'] == 'M' else None
    require(state['next_batch'] == expected and state['next_view'] == expected_view and
            (step == len(batches) or state['optimizer']['param_groups'][0]['lr'] == lrs[step]),
            'Checkpoint next batch or LR')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state


def score_views(arm, model, original, short, cal, dev):
    model.eval()
    return (score(arm, model, original, cal)[0].numpy(),
            score(arm, model, original, dev)[0].numpy(),
            score(arm, model, short, dev)[0].numpy(),
            score(arm, model, short, cal)[0].numpy())


def run(root, cfg, key, seed, direction, arm, regime):
    started = perf_counter()
    require(torch.__version__ == '2.8.0+cu128', 'Training runtime changed')
    frozen, indices, layouts, _ = inputs(root, cfg)
    target = root / 'short.pt'
    view_receipt = read_json(root / 'views.json')
    require(all(view_receipt[name] == value for name, value in key.items()) and
            sha(target) == view_receipt['sha256'], 'Short cache identity')
    alternate = torch.load(target, weights_only=True, map_location='cpu', mmap=True)
    original, short = frozen['residual'], alternate['residual']
    require(short.shape == original.shape and short.dtype == original.dtype, 'Alternate data shape')
    cal = torch.as_tensor(indices['calibration'])
    dev = torch.as_tensor(np.sort(layouts[str(cfg['sensitivity_panel'])].ravel()))
    require(bool(alternate['covered'][torch.cat((cal, dev, torch.as_tensor(indices['train'])))].all()),
            'Incomplete materialized views')
    io_time = perf_counter() - started
    recipe = old_config(root, cfg)
    batches, flags, lrs, plan = schedule(cfg, recipe, frozen['rows'], seed, direction)
    directory = model_dir(root, seed, direction, arm, regime)
    directory.mkdir(parents=True, exist_ok=True)
    order, view_order = plan['order_sha256'], plan['views_sha256'] if regime == 'M' else 'original-only'
    identity = dict(**key, seed=seed, direction=direction, arm=arm, regime=regime,
                    order=order, view_order=view_order, lr=plan['lr_sha256'],
                    short_sha256=view_receipt['sha256'], backend=cfg['backends'][arm])
    progress = directory / 'latest.pt'
    scores_path = directory / 'scores.npz'
    finished = directory / 'complete.json'
    if finished.is_file():
        existing = read_json(finished)
        require(all(existing[name] == value for name, value in identity.items()) and
                sha(scores_path) == existing['scores_sha256'] and sha(progress) == existing['checkpoint_sha256'],
                'Completed endpoint integrity')
        return
    if regime == 'D':
        plan.update(short_by_row={}, short_by_role={role: 0 for role in plan['short_by_role']})
    report(directory / 'schedule.json', dict(**identity, **plan))
    torch.cuda.reset_peak_memory_stats()
    model = new_model(cfg, recipe, frozen, seed, arm)
    _, original_end = old_endpoint({**cfg, 'updates': cfg['original_updates'], 'visits': 57840}, recipe, seed, arm)
    initial = digest_state(model)
    require(initial == original_end['initial_sha256'], 'Frozen initial parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'])
    labels = torch.tensor([row['label'] for row in frozen['rows']], dtype=torch.float32)
    resumed = progress.is_file()
    step = visits = short_visits = 0
    compute = input_io = checkpoint_io = 0.
    reloaded = False
    if resumed:
        state = reload_checkpoint(progress, identity, batches, flags, lrs, model, optimizer, scheduler)
        step, visits, short_visits = (state[field] for field in ('step', 'visits', 'short_visits'))
        require(state['initial'] == initial and short_visits ==
                (sum(int(view.sum()) for view in flags[:step]) if regime == 'M' else 0), 'Resume training state')
        compute, input_io, checkpoint_io, reloaded = (state[k] for k in
            ('compute', 'input_io', 'checkpoint_io', 'checkpoint_roundtrip'))
        require(seed != cfg['seeds'][0] or step < cfg['restart_step'] or reloaded,
                'First-block checkpoint interrupted before the roundtrip receipt')
        del state
    model.train()
    section = perf_counter()
    section_io = input_io
    for step in range(step + 1, cfg['steps'] + 1):
        require(optimizer.param_groups[0]['lr'] == lrs[step-1], 'Learning-rate drift')
        batch, view = batches[step-1], flags[step-1]
        optimizer.zero_grad(set_to_none=True)
        begin = perf_counter()
        clips = original[batch]
        if regime == 'M':
            clips[view] = short[batch[view]]
            short_visits += int(view.sum())
        y = labels[batch]
        input_io += perf_counter() - begin
        losses = []
        for x, target_y in zip(clips.split(cfg['micro_batch']), y.split(cfg['micro_batch']), strict=True):
            logits, _ = predict(arm, model, x.cuda(), rates=True)
            loss = F.binary_cross_entropy_with_logits(logits, target_y.cuda(), reduction='sum') / len(batch)
            loss.backward()
            losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        visits += len(batch)
        if step in plan['lr_boundaries']:
            scheduler.step()
        first_block = seed == cfg['seeds'][0] and step == cfg['restart_step']
        if not (first_block or step % cfg['checkpoint_every'] == 0 or step == cfg['steps']):
            continue
        loss = float(torch.stack(losses).sum())
        require(np.isfinite(loss), 'Nonfinite loss')
        torch.cuda.synchronize()
        compute += perf_counter() - section - (input_io - section_io)
        begin = perf_counter()
        state = dict(identity=identity, initial=initial, step=step, visits=visits, short_visits=short_visits,
                     next_batch=tensor_sha(batches[step]) if step < len(batches) else None,
                     next_view=tensor_sha(flags[step]) if step < len(flags) and regime == 'M' else None,
                     model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), compute=compute,
                     input_io=input_io, checkpoint_io=checkpoint_io, checkpoint_roundtrip=reloaded)
        atomic(progress, lambda stream: torch.save(state, stream))
        if first_block:
            before = digest_state(model)
            disk = torch.load(progress, map_location='cpu', weights_only=True)
            for parameter, stored in zip(optimizer.state.values(), disk['optimizer']['state'].values(), strict=True):
                require(all(torch.equal(parameter[name].cpu(), stored[name]) for name in parameter),
                        'Optimizer roundtrip differs')
            require(disk['scheduler'] == scheduler.state_dict() and torch.equal(disk['cpu_rng'], torch.get_rng_state())
                    and all(torch.equal(a, b) for a, b in zip(disk['cuda_rng'], torch.cuda.get_rng_state_all(), strict=True)),
                    'Scheduler or RNG roundtrip differs')
            del disk
            reload_checkpoint(progress, identity, batches, flags, lrs, model, optimizer, scheduler)
            require(digest_state(model) == before, 'Checkpoint model roundtrip differs')
            reloaded = True
            state['checkpoint_roundtrip'] = True
            atomic(progress, lambda stream: torch.save(state, stream))
        checkpoint_io += perf_counter() - begin
        print(seed, direction, arm, regime, step, visits, short_visits, round(loss, 6), flush=True)
        section, section_io = perf_counter(), input_io
    require(visits == cfg['visits'] and short_visits == cfg['visits'] * cfg['train_alt_fraction'][regime],
            'Effective visits or short views differ')
    began = perf_counter()
    scored = score_views(arm, model, original, short, cal, dev)
    final_state = reload_checkpoint(progress, identity, batches, flags, lrs, model, optimizer, scheduler)
    require(final_state['step'] == cfg['steps'], 'Endpoint checkpoint')
    del final_state
    replay = score_views(arm, model, original, short, cal, dev)
    cutoffs = freeze_thresholds(scored[0], cfg)
    require(all(np.array_equal(a, b) for a, b in zip(scored, replay, strict=True))
            and cutoffs == freeze_thresholds(replay[0], cfg), 'Endpoint prediction or threshold replay differs')
    atomic(scores_path, lambda stream: np.savez_compressed(
        stream, cal_indices=cal.numpy(), dev_indices=dev.numpy(), calibration=scored[0],
        original=scored[1], short320=scored[2], short_calibration=scored[3]))
    report(finished, dict(**identity, initial_sha256=initial, steps=cfg['steps'], visits=visits,
                          short_visits=short_visits, checkpoint_roundtrip=reloaded, resumed=resumed,
                          prediction_max_abs_delta=0., threshold_changes=0, cutoffs=cutoffs,
                          checkpoint_sha256=sha(progress), scores_sha256=sha(scores_path),
                          compute_seconds=compute, input_io_seconds=input_io, source_io_seconds=io_time,
                          checkpoint_io_seconds=checkpoint_io, evaluation_seconds=perf_counter()-began,
                          service_seconds=perf_counter()-started, throughput=visits/(compute+input_io),
                          peak_bytes=torch.cuda.max_memory_allocated(), free_bytes=shutil.disk_usage(root).free))


def historical(root, cfg, key, arm):
    frozen, indices, _, _ = inputs(root, cfg)
    recipe = old_config(root, cfg)
    path, _ = old_endpoint({**cfg, 'updates': cfg['original_updates'], 'visits': 57840}, recipe, cfg['seeds'][0], arm)
    model = new_model(cfg, recipe, frozen, cfg['seeds'][0], arm)
    checkpoint = torch.load(path / 'checkpoint.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    cal, dev = (torch.as_tensor(indices[name]) for name in ('calibration', 'development_test'))
    values = [score(arm, model, frozen['residual'], ix, rates=ix is dev)[0].numpy() for ix in (cal, dev)]
    error = verify_score(*values, dev, path / 'scores.npz', 1e-5)
    report(root / f'historical-{arm}.json', dict(**key, max_abs_delta=error, threshold_changes=0))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    root = Path(sys.argv[1])
    cfg, key = context(root)
    if sys.argv[2] == 'historical':
        historical(root, cfg, key, sys.argv[3])
    else:
        seed, direction, arm, regime = sys.argv[2:]
        require(int(seed) in cfg['seeds'] and direction in ('H', 'W') and
                arm in cfg['arms'] and regime in cfg['regimes'], 'Unregistered training cell')
        run(root, cfg, key, int(seed), direction, arm, regime)
