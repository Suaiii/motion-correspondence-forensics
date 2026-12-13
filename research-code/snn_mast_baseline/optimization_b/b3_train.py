"""Fixed-budget coverage training, gated replay and resumable endpoints."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

from b3_data import DOCS, FEATURES, context, frozen_inputs
from readout import SUMMARY, read_json, require, sha
from p08_learning import cursor, predict, score
from p08_overnight import atomic, report, tensor_sha
from train_temporal import make_scoring_model
import numpy as np
import torch
from torch.nn import functional as F


def old_config(root, cfg):
    path = root / 'frozen-trainer' / 'OVERNIGHT_TRAIN_CONFIG_20261213.json'
    require(sha(path) == cfg['train_config_sha256'], 'Original recipe hash')
    return read_json(path)


def old_endpoint(cfg, recipe, seed, arm):
    path = Path(recipe['run']) / 'curves' / f'seed{seed}' / arm / 'update918'
    receipt = read_json(path / 'receipt.json')
    summary = read_json(SUMMARY)['matrix'][str(seed)][arm]['checkpoints']['918']
    for name, field in (('checkpoint.pt', 'checkpoint_sha256'), ('scores.npz', 'scores_sha256')):
        require(sha(path / name) == receipt[field] == summary[field], 'Original endpoint identity')
    require((receipt['seed'], receipt['arm'], receipt['update'], receipt['visits'], receipt['atan_backward'], receipt['code_commit'])
            == (seed, arm, cfg['updates'], cfg['visits'], cfg['backends'][arm], cfg['trainer']), 'Original endpoint contract')
    return path, receipt


def role_stream(pool, salt):
    generator = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], 'little'))
    while True:
        yield from pool[torch.randperm(len(pool), generator=generator)].tolist()


def schedule(cfg, recipe, frozen_rows, rows, seed):
    train = torch.tensor([index for index, row in enumerate(frozen_rows) if row['split'] == 'train'])
    roles = [row['archive_role'] for row in rows]
    streams = {role: role_stream(torch.tensor([index for index, row in enumerate(rows) if row['split'] == 'train'
               and row['archive_role'] == role]), f'{cfg["role_stream_salt"]}|{seed}|{role}') for role in cfg['roles']}
    original, expanded, old_sampler = [], [], None
    for epoch, repeat, batch, order, generator, group in cursor(recipe, train, seed):
        original.append(group)
        expanded.append(torch.tensor([next(streams[roles[index]]) for index in group.tolist()]))
        if len(original) == cfg['updates']:
            old_sampler = (epoch, repeat, batch, tensor_sha(order), tensor_sha(generator.get_state()))
        if len(original) == cfg['updates'] + 1:
            break
    require(len(original) == cfg['updates'] + 1 and sum(map(len, original[:-1])) == cfg['visits']
            and Counter(map(len, original[:-1])) == {64: 870, 45: cfg['tail_steps']}, 'Schedule visits/tails')
    counts = Counter()
    for baseline, replacement in zip(original, expanded, strict=True):
        require([roles[index] for index in baseline.tolist()] == [roles[index] for index in replacement.tolist()], 'Role slot changed')
        counts.update(replacement.tolist())
    counts.subtract(expanded[-1].tolist())
    positive_counts = {index: count for index, count in counts.items() if count > 0}
    require(len(positive_counts) == 1452 and all(rows[index]['split'] == 'train' for index in positive_counts), 'Sampler coverage')
    probe = torch.optim.AdamW([torch.zeros(1, requires_grad=True)], lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(probe, recipe['epochs'])
    trajectory = []
    for update in range(1, cfg['updates'] + 1):
        trajectory.append(probe.param_groups[0]['lr'])
        if update % cfg['schedule_period'] == 0:
            probe.step()
            scheduler.step()
    lrs = np.array(trajectory, dtype='<f8')
    evidence = dict(original_order_sha256=tensor_sha(torch.cat(original[:-1])), expanded_order_sha256=tensor_sha(torch.cat(expanded[:-1])),
        lr_sha256=hashlib.sha256(lrs.tobytes()).hexdigest(), lr_segments=list(dict.fromkeys(trajectory)),
        visits=sum(positive_counts.values()), tails=cfg['tail_steps'], train_samples=len(positive_counts),
        role_visits={role: sum(count for i, count in positive_counts.items() if roles[i] == role) for role in cfg['roles']},
        new_visits=sum(count for i, count in positive_counts.items() if i >= len(frozen_rows)),
        next_batch_sha256=tensor_sha(expanded[-1]), original_final_cursor=list(old_sampler))
    return original, expanded, lrs, evidence, positive_counts


def new_model(cfg, recipe, frozen, seed, arm):
    torch.manual_seed(seed)
    return make_scoring_model(arm, frozen, recipe['scale'], atan_backward=cfg['backends'][arm]).cuda()


def digest_state(model):
    return hashlib.sha256(json.dumps({name: tensor_sha(value) for name, value in model.state_dict().items()},
                                     sort_keys=True).encode()).hexdigest()


def verify_score(cal, dev, indices, path, tolerance=0.):
    with np.load(path, allow_pickle=False) as archive:
        require(np.array_equal(archive['dev_indices'], indices.numpy()), 'Score global indices differ')
        ref_cal, ref_dev = archive['calibration'], archive['exact']
    error = max(float(np.max(np.abs(cal - ref_cal))), float(np.max(np.abs(dev - ref_dev))))
    require(error <= tolerance, f'Replayed score changed: {error}')
    for rank in (5, 21):
        cut = np.sort(ref_cal)[-rank]
        require(np.sort(cal)[-rank] == cut and np.array_equal(dev > cut, ref_dev > cut), 'Threshold replay changed')
    return error


def run(root, cfg, key, seed, arm):
    worker_start = perf_counter()
    recipe = old_config(root, cfg)
    frozen, identities, _, _ = frozen_inputs(root, cfg)
    read_io = perf_counter() - worker_start
    base_size = len(frozen['rows'])
    began = perf_counter()
    cache_receipt = read_json(root / 'cache.json')
    require(all(cache_receipt[item] == value for item, value in key.items())
            and sha(root / 'increment.pt') == cache_receipt['increment_sha256'], 'Increment receipt identity')
    increment = torch.load(root / 'increment.pt', weights_only=True, map_location='cpu', mmap=True)
    require(len(increment['rows']) == 255 and len({r['ancestor_id'] for r in increment['rows']}) == 85, 'Increment shape')
    for index, row in enumerate(increment['rows']):
        require(row['cache_index'] == base_size + index and row['split'] == 'train'
                and row['label'] == int(row['archive_role'] != 'real')
                and all(tensor_sha(increment[name][index]) == row['feature_sha256'][name] for name in FEATURES), 'Increment cache row mismatch')
    rows = frozen['rows'] + increment['rows']
    require(len({row['sample_id'] for row in rows}) == len(rows), 'Repeated sample identity')
    feature = torch.cat((frozen['residual'], increment['residual']))
    read_io += perf_counter() - began
    cal_idx, dev_idx = (torch.from_numpy(identities[0][split]) for split in ('calibration', 'development_test'))
    labels = torch.tensor([row['label'] for row in rows], dtype=torch.float32)
    original, batches, lrs, plan, visits_by_row = schedule(cfg, recipe, frozen['rows'], rows, seed)
    path, old = old_endpoint(cfg, recipe, seed, arm)
    archived = torch.load(path / 'checkpoint.pt', map_location='cpu', weights_only=True, mmap=True)
    require(old['first_step']['batch_sha256'] == tensor_sha(original[0]) and list(archived['sampler']) == plan['original_final_cursor']
            and all(item['lr'] == lrs[item['update'] - 1] for item in old['history'] if item['update'] <= cfg['updates'])
            and old['next_lr'] == lrs[-1], 'Old schedule replay failed')
    destination = root / f'{seed}-{arm}'
    destination.mkdir(exist_ok=True)
    identity = dict(**key, seed=seed, arm=arm, backend=cfg['backends'][arm], increment_sha256=cache_receipt['increment_sha256'],
                    order=plan['expanded_order_sha256'], lrs=plan['lr_sha256'])
    if (destination / 'complete.json').exists():
        previous = read_json(destination / 'complete.json')
        require(all(previous[name] == value for name, value in identity.items())
                and sha(destination / 'scores.npz') == previous['scores_sha256']
                and sha(destination / 'latest.pt') == previous['checkpoint_sha256'], 'Completed arm identity changed')
        return
    report(destination / 'schedule.json', dict(**identity, **plan, visits_by_row=visits_by_row))
    torch.cuda.reset_peak_memory_stats()
    model = new_model(cfg, recipe, frozen, seed, arm)
    initial = digest_state(model)
    require(initial == old['initial_sha256'] == archived['initial_sha256'], 'Original initial parameters differ')
    old_replay = None
    if seed == cfg['seeds'][0]:
        model.load_state_dict(archived['model'], strict=True)
        model.eval()
        before_cal, _ = score(arm, model, feature, cal_idx)
        before_dev, _ = score(arm, model, feature, dev_idx, rates=True)
        old_replay = verify_score(before_cal.numpy(), before_dev.numpy(), dev_idx, path / 'scores.npz', 1e-5)
        model = new_model(cfg, recipe, frozen, seed, arm)
        require(digest_state(model) == initial, 'Initial parameters changed on reset')
    del archived
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, recipe['epochs'])
    state_path = destination / 'latest.pt'
    done, visits, compute, input_io, checkpoint_io = 0, 0, 0., 0., 0.
    history = []
    resumed = state_path.is_file()
    roundtrip = False
    block = torch.zeros(8, device='cuda')

    def restore(saved):
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        block.copy_(saved['block'])

    if resumed:
        saved = torch.load(state_path, map_location='cpu', weights_only=True)
        require(saved['identity'] == identity and saved['initial'] == initial, 'Checkpoint recovery identity')
        done, visits, compute, input_io, checkpoint_io, history, roundtrip = [saved[k] for k in (
            'step', 'visits', 'compute', 'input_io', 'checkpoint_io', 'history', 'roundtrip')]
        require(tensor_sha(batches[done]) == saved['next_batch'] and visits == sum(map(len, batches[:done])), 'Resumed cursor')
        restore(saved)
        del saved
    model.train()
    training_started = segment_started = perf_counter()
    segment_io = input_io
    for update, batch in enumerate(batches[done:-1], done + 1):
        require(optimizer.param_groups[0]['lr'] == lrs[update - 1], 'Live LR drift')
        optimizer.zero_grad(set_to_none=True)
        losses = []
        started = perf_counter()
        cpu_micro = [(feature[indices], labels[indices]) for indices in batch.split(cfg['micro_batch'])]
        prepared = perf_counter()
        input_io += prepared - started
        for features, targets in cpu_micro:
            logits, activity = predict(arm, model, features.cuda(), rates=True)
            block += activity.sum(0)
            loss = F.binary_cross_entropy_with_logits(logits, targets.cuda(), reduction='sum') / len(batch)
            loss.backward()
            losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        visits += len(batch)
        if update % cfg['schedule_period'] == 0:
            scheduler.step()
        mark = update % 100 == 0 or update in (1, 4, cfg['updates']) or update % cfg['schedule_period'] == 0
        if mark:
            scalar = float(torch.stack(losses).sum())
            require(np.isfinite(scalar), 'Nonfinite training loss')
            history.append(dict(update=update, loss=scalar, lr=float(lrs[update - 1])))
        if not mark:
            continue
        torch.cuda.synchronize()
        compute += perf_counter() - segment_started - (input_io - segment_io)
        start_io = perf_counter()
        if update == 4 and seed == cfg['seeds'][0]:
            roundtrip = True
        state = dict(identity=identity, step=update, initial=initial, visits=visits, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), next_batch=tensor_sha(batches[update]), compute=compute,
                     input_io=input_io, checkpoint_io=checkpoint_io, history=history, roundtrip=roundtrip, block=block)
        atomic(state_path, lambda stream: torch.save(state, stream))
        if update == 4 and seed == cfg['seeds'][0]:
            disk = torch.load(state_path, weights_only=True, map_location='cpu')
            before = digest_state(model)
            for parameter, disk_state in zip(optimizer.state.values(), disk['optimizer']['state'].values(), strict=True):
                require(all(torch.equal(parameter[name].cpu(), disk_state[name]) for name in parameter), 'Checkpoint optimizer roundtrip')
            require(scheduler.state_dict() == disk['scheduler'] and torch.equal(torch.get_rng_state(), disk['cpu_rng'])
                    and all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), disk['cuda_rng'], strict=True)), 'Checkpoint scheduler or RNG roundtrip')
            restore(disk)
            require(disk['next_batch'] == tensor_sha(batches[4]) and digest_state(model) == before, 'Checkpoint model or cursor roundtrip')
        checkpoint_io += perf_counter() - start_io
        print(seed, arm, update, visits, round(scalar, 5), flush=True)
        segment_started, segment_io = perf_counter(), input_io
    train_wall = perf_counter() - training_started
    require(visits == cfg['visits'], 'Visit budget changed')
    model.eval()
    started = perf_counter()
    calibration, _ = score(arm, model, feature, cal_idx)
    dev, _ = score(arm, model, feature, dev_idx, rates=True)
    target = destination / 'scores.npz'
    atomic(target, lambda stream: np.savez_compressed(stream, calibration=calibration.numpy(), exact=dev.numpy(), dev_indices=dev_idx.numpy()))
    reload = torch.load(state_path, map_location='cpu', weights_only=True, mmap=True)
    require(reload['step'] == cfg['updates'] and reload['visits'] == visits and reload['identity'] == identity, 'Endpoint identity')
    model.load_state_dict(reload['model'], strict=True)
    replay_cal, _ = score(arm, model, feature, cal_idx)
    replay_dev, _ = score(arm, model, feature, dev_idx, rates=True)
    error = verify_score(replay_cal.numpy(), replay_dev.numpy(), dev_idx, target)
    thresholds = {str(alpha): float(np.sort(calibration.numpy())[-rank]) for alpha, rank in ((.05, 21), (.01, 5))}
    report(destination / 'complete.json', dict(**identity, visits=visits, updates=cfg['updates'], initial_sha256=initial,
        checkpoint_roundtrip=roundtrip, resumed=resumed, endpoint_replay_max_abs_delta=error, old_replay_max_abs_delta=old_replay,
        scores_sha256=sha(target), checkpoint_sha256=sha(state_path), thresholds=thresholds,
        source_and_cache_io_seconds=read_io, train_input_io_seconds=input_io, checkpoint_io_seconds=checkpoint_io,
        train_compute_seconds=compute, train_wall_this_call_seconds=train_wall, train_throughput=visits / (compute + input_io),
        evaluation_wall_seconds=perf_counter() - started, gpu_service_wall_seconds=perf_counter() - worker_start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(), free_bytes=shutil.disk_usage(root).free))


if __name__ == '__main__':
    directory, seed_arg, arm_arg = sys.argv[1:]
    output = Path(directory)
    config, identity = context(output)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    require(str(torch.__version__) == '2.8.0+cu128', 'Training toolchain changed')
    require(int(seed_arg) in config['seeds'] and arm_arg in config['arms'], 'Unexpected training model')
    run(output, config, identity, int(seed_arg), arm_arg)
