"""Resume the registered P0.8 paired development trajectories on one GPU."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import auc
from model import validate_atan_backward
from p08_followup import inputs
from p08_learning import GROUPS, cursor, predict, score
from run import digest
from summarize_r016_cache_fix import frozen_cut
from train_temporal import make_scoring_model


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, writer):
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as out:
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        Path(name).unlink(missing_ok=True)


def report(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False) + '\n').encode()))


def read(path):
    return json.loads(path.read_text())


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def pairs(config):
    for i, seed in enumerate(config['seeds']):
        for arm in config['arms'][::(-1 if i % 2 else 1)]:
            yield seed, arm


def schedule(cfg, train, seed):
    groups = list(cursor(cfg, train, seed))
    per_epoch = cfg['repeats_per_epoch'] * ((len(train) + 63) // 64)
    length = len(groups)
    tails = [len(g[-1]) for g in groups if g[2] == (len(train) + 63) // 64 - 1]
    if length != 3230 or per_epoch != 323 or tails != [45] * 170:
        raise ValueError('Registered schedule or tail changed')
    if any(len(g[-1]) != 64 for g in groups if g[2] != 18):
        raise ValueError('Unexpected effective batch')
    used = groups[:3060]
    return dict(full_updates=length, endpoint=3060, tails=len(tails), endpoint_tails=sum(len(g[-1]) == 45 for g in used),
                visits=sum(len(g[-1]) for g in used), per_epoch=per_epoch,
                epoch_at_next_update=groups[3060][0], next_batch_sha256=tensor_sha(groups[3060][-1]),
                train_order_sha256=tensor_sha(torch.cat([g[-1] for g in used])))


def metrics(cal, dv, rows, idx):
    roles = np.array([rows[i]['generator'] or 'real' for i in idx.tolist()])
    real = roles == 'real'
    v = dv.numpy(); c = cal.numpy()
    a = {g: auc(v[real].tolist(), v[roles == g].tolist()) for g in GROUPS}
    a['macro'] = float(np.mean(list(a.values())))
    out = {}
    for alpha in (0.01, 0.05):
        cut = float(frozen_cut(c, alpha))
        out[str(alpha)] = dict(threshold=cut, calibration_fpr=float((c > cut).mean()),
                               fpr=float((v[real] > cut).mean()),
                               recall={g: float((v[roles == g] > cut).mean()) for g in GROUPS})
    return a, out


def verify_stamp(dest, key, update):
    receipt = read(dest / f'update{update}' / 'receipt.json')
    stamp = dest / f'update{update}'
    if any(receipt[k] != v for k, v in key.items()) or receipt['update'] != update:
        raise ValueError(f'Checkpoint identity mismatch: {stamp}')
    for filename, field in [('checkpoint.pt', 'checkpoint_sha256'), ('scores.npz', 'scores_sha256')]:
        if digest(stamp / filename) != receipt[field]:
            raise ValueError(f'Checkpoint digest mismatch: {stamp / filename}')
    return receipt


def arm_run(cfg, exact, dest, key, *, marks, stop, reload_test=False):
    dest.mkdir(parents=True, exist_ok=True)
    meta = dest / 'identity.json'
    if meta.exists() and read(meta) != key:
        raise ValueError(f'Existing directory belongs to another task: {dest}')
    if not meta.exists():
        if any(dest.iterdir()):
            raise ValueError(f'Unknown contents in new task directory: {dest}')
        report(meta, key)
    done_path = dest / 'complete.json'
    if done_path.exists():
        done = read(done_path)
        if any(done[k] != v for k, v in key.items()) or done['stop'] != marks[-1]:
            raise ValueError(f'Completion identity mismatch: {dest}')
        if any(digest(dest / f'update{u}' / 'receipt.json') != done['receipts'][str(u)] for u in marks):
            raise ValueError(f'Completion receipt digest mismatch: {dest}')
        for u in marks:
            verify_stamp(dest, key, u)
        return done
    rows, feature = exact['rows'], exact['residual']
    idx = lambda s: torch.tensor([i for i, r in enumerate(rows) if r['split'] == s])
    train, cal, dev = map(idx, ('train', 'calibration', 'development_test'))
    labels = torch.tensor([r['label'] for r in rows], dtype=torch.float32)
    if len(train) != 1197 or len(cal) != 400 or labels[cal].any() or len(dev) != 3000:
        raise ValueError('Split or calibration mismatch')
    seed, arm, backend = (key[k] for k in ('seed', 'arm', 'atan_backward'))
    plan = schedule(cfg, train, seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = make_scoring_model(arm, exact, cfg['scale'], atan_backward=backend).cuda()
    initial = {k: tensor_sha(v) for k, v in model.state_dict().items()}
    initial_sha = hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest()
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, cfg['epochs'])
    replay = cursor(cfg, train, seed)
    state_path = dest / 'latest.pt'
    restored = False
    step, visits, seconds = 0, 0, 0.
    history, first_step = [], None
    start_time = now()
    block = torch.zeros(8, device='cuda')
    if state_path.exists():
        s = torch.load(state_path, map_location='cpu', weights_only=True)
        if s['key'] != key or s['initial_sha256'] != initial_sha:
            raise ValueError('Recovery state identity mismatch')
        step, visits, seconds, history, first_step, start_time = (s[k] for k in
            ('update', 'visits', 'seconds', 'history', 'first_step', 'started_at'))
        if step > marks[-1]:
            raise ValueError('Recovery state passed registered stop')
        for _ in range(step):
            position = next(replay)
        e, r, b, order, rng, _ = position
        sampled = (e, r, b, tensor_sha(order), tensor_sha(rng.get_state()))
        if sampled != tuple(s['sampler']):
            raise ValueError('Restored sampler cursor mismatch')
        model.load_state_dict(s['model']); optim.load_state_dict(s['optimizer']); scheduler.load_state_dict(s['scheduler'])
        torch.set_rng_state(s['torch_rng']); torch.cuda.set_rng_state_all(s['cuda_rng'])
        block.copy_(s['block']); restored = True
        del s
    for u in marks:
        if u < step:
            verify_stamp(dest, key, u)
    saved_at = seconds
    torch.cuda.synchronize()
    started = perf_counter()

    def progress(state, **extra):
        rate = visits / seconds if seconds else None
        report(dest / 'progress.json', dict(**key, state=state, update=step, started_at=start_time,
               heartbeat=now(), visits=visits, train_seconds=seconds, videos_per_second=rate,
               eta_train_seconds=(plan['visits'] - visits) / rate if rate and stop == 3060 else None,
               plan=plan, restored=restored, **extra))

    def evaluate():
        stamp = dest / f'update{step}'
        stamp.mkdir(exist_ok=True)
        if (stamp / 'receipt.json').exists():
            return verify_stamp(dest, key, step)
        if not state_path.exists():
            raise ValueError('Evaluation has no durable training state')
        progress('evaluation_pending')
        target = stamp / 'checkpoint.pt'
        tmp_link = stamp / '.checkpoint.link'
        tmp_link.unlink(missing_ok=True)
        os.link(state_path, tmp_link)
        os.replace(tmp_link, target)
        model.eval()
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        tr, _ = score(arm, model, feature, train)
        ca, _ = score(arm, model, feature, cal)
        dv, rates = score(arm, model, feature, dev, rates=True)
        torch.set_rng_state(rng); torch.cuda.set_rng_state_all(cuda_rng)
        model.train()
        if step in marks:
            a, thresholds = metrics(ca, dv, rows, dev)
        y = labels[train].bool()
        atomic(stamp / 'scores.npz', lambda f: np.savez_compressed(f, calibration=ca.numpy(), exact=dv.numpy(), dev_indices=dev.numpy()))
        data = dict(**key, update=step, started_at=start_time, scored_at=now(), visits=visits,
                    train_seconds=seconds, videos_per_second=visits / seconds,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    first_step=first_step, history=history, initial_sha256=initial_sha,
                    train_auroc=auc(tr[~y].tolist(), tr[y].tolist()), auroc=a, thresholds=thresholds,
                    eval_block_nonzero=rates, training_block_nonzero=(block / visits).tolist(),
                    next_lr=optim.param_groups[0]['lr'], checkpoint_sha256=digest(target),
                    scores_sha256=digest(stamp / 'scores.npz'))
        report(stamp / 'receipt.json', data)
        return data

    if step in marks:
        evaluate()
        torch.cuda.synchronize(); started = perf_counter()
    progress('training')
    next_info = None
    model.train()
    for position in replay:
        e, r, b, order, rng, group = position
        if step >= stop:
            next_info = dict(epoch=e, repeat=r, batch=b, rows=len(group), sha256=tensor_sha(group),
                             lr=optim.param_groups[0]['lr'])
            break
        step += 1
        optim.zero_grad(set_to_none=True)
        losses = []
        for micro in group.split(8):
            pred, activity = predict(arm, model, feature[micro].cuda(), rates=True)
            block += activity.sum(0)
            loss = F.binary_cross_entropy_with_logits(pred, labels[micro].cuda(), reduction='sum') / len(group)
            loss.backward(); losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step(); visits += len(group)
        if step == 1 or step % 100 == 0 or step in marks or reload_test:
            value = torch.stack(losses).sum().item()
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite training loss')
            history.append(dict(update=step, loss=value, lr=optim.param_groups[0]['lr']))
            if step == 1:
                first_step = dict(next_weights={k: tensor_sha(v) for k, v in model.state_dict().items()} if reload_test else None,
                                  batch_sha256=tensor_sha(group), lr=optim.param_groups[0]['lr'])
            seconds = saved_at + perf_counter() - started
            progress('training')
            print(seed, arm, history[-1], flush=True)
        boundary = (step % plan['per_epoch'] == 0)
        if boundary:
            scheduler.step()
        if boundary or step in marks or step == stop:
            torch.cuda.synchronize()
            seconds = saved_at + perf_counter() - started
            s = dict(key=key, update=step, visits=visits, seconds=seconds, first_step=first_step, history=history,
                     started_at=start_time, initial_sha256=initial_sha, model=model.state_dict(),
                     optimizer=optim.state_dict(), scheduler=scheduler.state_dict(), block=block,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     sampler=(e, r, b, tensor_sha(order), tensor_sha(rng.get_state())))
            atomic(state_path, lambda f: torch.save(s, f))
            if step in marks:
                evaluate()
            saved_at = seconds
            torch.cuda.synchronize(); started = perf_counter()
    if step != stop or next_info is None:
        raise ValueError('Sampler stopped before explicit endpoint or has no next batch')
    if step == 3060 and next_info['sha256'] != plan['next_batch_sha256']:
        raise ValueError('Unexpected sampler continuation at 3060')
    if step != marks[-1]:
        progress('interrupted_for_resume_test', next=next_info)
        return None
    receipts = {str(u): verify_stamp(dest, key, u) for u in marks}
    data = dict(**key, stop=step, next=next_info, receipts={str(u): digest(dest / f'update{u}' / 'receipt.json') for u in marks},
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in receipts.values()), exit_code=0,
                finished_at=now(), train_seconds=seconds, visits=visits, videos_per_second=visits / seconds)
    progress('complete', next=next_info)
    report(done_path, data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('smoke', 'queue'))
    p.add_argument('config', type=Path); p.add_argument('commit'); p.add_argument('--smoke-case', choices=('torch', 'triton', 'interrupt', 'resume'))
    a = p.parse_args(); cfg = read(a.config)
    if (cfg['checkpoints'], cfg['seeds'], cfg['arms'], cfg['epochs'], cfg['repeats_per_epoch']) != (
            [918, 3060], [101,103,107,109,113,127,131,137,139,149,151,157,163,167], ['i1d1','i1d0'], 10, 17):
        raise ValueError('Unexpected registered training settings')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    validate_atan_backward('triton', 'cuda')
    base = Path(cfg['run']); base.mkdir(parents=True, exist_ok=True)
    prov = dict(run=cfg['run'], config_sha256=digest(a.config), code_commit=a.commit,
                cache_sha256=cfg['views']['exact']['sha256'], torch_version=str(torch.__version__))
    with Path(cfg['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exact, prior = inputs(cfg)
        del prior
        if a.mode == 'smoke':
            if not a.smoke_case:
                p.error('--smoke-case is required for smoke')
            name = a.smoke_case
            destination = base / 'preflight' / ('resumed' if name in ('interrupt', 'resume') else name)
            key = dict(**prov, atan_backward='torch' if name == 'torch' else 'triton', seed=17, arm='i1d1', protocol='smoke')
            if name == 'resume' and not (destination / 'latest.pt').is_file():
                raise ValueError('No on-disk state to resume')
            arm_run(cfg, exact, destination, key, marks=[8], stop=4 if name == 'interrupt' else 8, reload_test=True)
            return
        from p08_overnight_preflight import verify
        admission = read(base / 'preflight' / 'admission.json')
        if admission != verify(base, prov):
            raise ValueError('Live preflight verification differs from admission receipt')
        failures = []
        for seed, arm in pairs(cfg):
            dest = base / 'curves' / f'seed{seed}' / arm
            key = dict(**prov, atan_backward='triton' if arm == 'i1d1' else 'torch', seed=seed, arm=arm, protocol='paired')
            try:
                arm_run(cfg, exact, dest, key, marks=cfg['checkpoints'], stop=3060)
            except (RuntimeError, OSError) as error:
                if not (isinstance(error, OSError) or isinstance(error, torch.cuda.OutOfMemoryError)):
                    raise
                failures.append(dict(seed=seed, arm=arm, time=now(), error=str(error), exit_code=1))
                report(base / 'queue_failures.json', failures)
                if isinstance(error, OSError):
                    raise
                torch.cuda.empty_cache()
        status = dict(**prov, finished_at=now(), failures=failures, arm_n=28, exit_code=int(bool(failures)))
        report(base / 'queue_result.json', status)
        return status['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
