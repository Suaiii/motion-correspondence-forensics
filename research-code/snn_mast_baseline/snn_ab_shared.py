"""Single-card handoff for the two frozen SNN development tracks (run on cloud)."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PROJECT = Path('/root/autodl-tmp/cvpr27')
ROOT = PROJECT / 'runs/snn_ab_20261213_v1'
GPU_LOCK = PROJECT / 'runs/r016_training_20261201/gpu.lock'
SUMMARY = PROJECT / 'runs/r016_overnight_assay_20261213_v1/clean-summary.json'
SUMMARY_SHA = '26be2d7c44035962b31fcc7492e901812915dbb3eb64ad586aa25f12c38e76ab'
CACHE = PROJECT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
TRAIN = 'b93bc9c9f586c5c77b8130c71cd42936be39ec18'
SOURCE = PROJECT / ('incoming/r016_overnight_20261213_v1-' + TRAIN) / 'research-code/snn_mast_baseline'
PARTS = {'train': 1197, 'calibration': 400, 'development_test': 3000}
ARMS = ['i1d1', 'i1d0']


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(file):
    with file.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
        return h.hexdigest()


@contextlib.contextmanager
def exclusive(path, create=False):
    with path.open('a+b' if create else 'rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def gpu():
    start = time.monotonic()
    with exclusive(GPU_LOCK) as lock:
        def query(kind, fields):
            return subprocess.check_output(['nvidia-smi', '--query-' + kind + '=' + fields,
                '--format=csv,noheader,nounits'], text=True).strip()
        uuid = query('gpu', 'uuid').splitlines()[0]
        while uuid in query('compute-apps', 'gpu_uuid'):
            print('Waiting for other CUDA client on GPU 0', file=sys.stderr, flush=True)
            time.sleep(10)
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        print('GPU acquired', uuid, 'wait_s', round(time.monotonic()-start, 2), file=sys.stderr, flush=True)
        yield uuid, lock


def checked_archive(dest, key):
    receipt = json.loads((dest / 'ready.json').read_text())
    require(receipt['key'] == key, 'Unexpected shared cache identity; do not overwrite')
    require(sha(dest / 'features.npz') == receipt['sha256'], 'Corrupt shared archive; do not reuse')
    return receipt


def publish(dest, key, producer):
    # Only the elected producer ever requests the GPU. Publish directory + receipt together.
    with exclusive(dest.with_suffix('.writer.lock'), create=True):
        if dest.exists():
            return checked_archive(dest, key), 'hit'
        require(shutil.disk_usage(dest.parent).free > 2 * 1024**3, 'Low disk space: stop and report')
        temp = Path(tempfile.mkdtemp(dir=dest.parent, prefix='.' + dest.name + '-'))
        try:
            file = temp / 'features.npz'
            info = producer(file)
            report = dict(key=key, sha256=sha(file), details=info)
            (temp / 'ready.json').write_text(json.dumps(report, sort_keys=True, allow_nan=False) + '\n')
            for artifact in (file, temp / 'ready.json'):
                with artifact.open('rb') as handle:
                    os.fsync(handle.fileno())
                artifact.chmod(0o444)
            temp.rename(dest)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        return checked_archive(dest, key), 'created'


def original(seed, arm, split):
    require(sha(SUMMARY) == SUMMARY_SHA, 'Frozen source summary changed')
    summary = json.loads(SUMMARY.read_text())
    require(seed in summary['paired_seeds'] and summary['code_commit'] == TRAIN, 'Unexpected seed or source')
    rec = summary['matrix'][str(seed)][arm]['checkpoints']['918']
    stamp = PROJECT / summary['run'] / 'curves' / f'seed{seed}' / arm / 'update918'
    key = dict(script=sha(Path(__file__)), summary=SUMMARY_SHA, cache=rec['cache_sha256'],
               checkpoint=rec['checkpoint_sha256'], scores=rec['scores_sha256'], seed=seed, arm=arm,
               split=split, step=918, view='original', mask_seed=20261213, n=PARTS[split])
    dest = ROOT / 'shared' / f'{seed}-{arm}-918-{split}'

    def produce(file):
        import numpy as np
        import torch
        for name, digest in [('model.py', '9ced3fefb69084ed5edc58469c443ae20a84acb3cb4377a65521f1340f415d9a'),
                             ('train_temporal.py', '8b6162e8be12fc1d3bf91bec086fe5883f7f3a03479730f734b5d78513c1dd60')]:
            require(sha(SOURCE / name) == digest, 'Training module changed: ' + name)
        require(sha(CACHE) == key['cache'] and sha(stamp / 'scores.npz') == key['scores'] and
                sha(stamp / 'checkpoint.pt') == key['checkpoint'], 'Source hash mismatch')
        sys.path.insert(0, str(SOURCE))
        from train_temporal import make_scoring_model
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        exact = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
        rows = exact['rows']
        idx = torch.tensor([i for i, r in enumerate(rows) if r['split'] == split])
        require(len(idx) == PARTS[split] and len(set(r['sample_id'] for r in rows)) == len(rows), 'Row identities')
        require(len({(r['split'],r['ancestor_id']) for r in rows}) == len({r['ancestor_id'] for r in rows}), 'Ancestor overlap')
        ref = None
        with np.load(stamp / 'scores.npz', allow_pickle=False) as z:
            if split == 'development_test':
                require(np.array_equal(idx.numpy(), z['dev_indices']), 'Development order')
                ref = z['exact']
            if split == 'calibration':
                ref = z['calibration']
        state = torch.load(stamp / 'checkpoint.pt', weights_only=True, map_location='cpu')['model']
        outputs, gates, g = [], [], []
        mask = np.random.default_rng(key['mask_seed']).permutation(196).reshape(4, 49)
        with gpu() as (uuid, _), torch.inference_mode():
            started = time.monotonic()
            model = make_scoring_model(arm, exact, 2., atan_backward=rec['atan_backward']).eval().cuda()
            model.load_state_dict(state)
            for batch in idx.split(8):
                temporal, observed = model.temporal_features(exact['residual'][batch].cuda(), diagnostics=True,
                                                            block_rates=split == 'development_test')
                outputs.append(model.auxiliary_head(temporal).flatten().cpu())
                x = observed['gate']
                gates.append(x.cpu())
                g.append(torch.stack([x.mean(-1), x.amax(-1), x.std(-1, unbiased=False)], -1).cpu())
            stats = torch.cat(gates)
            require(tuple(stats.shape) == (len(idx), 8, 196), 'Unexpected gate shape')
            g = torch.cat(g).numpy()
            peak = torch.cuda.max_memory_allocated()
            elapsed = time.monotonic() - started
            del model, x, temporal, observed
            torch.cuda.empty_cache()
        logits = torch.cat(outputs).numpy()
        quadrants = stats.reshape(len(idx), 8, 2, 7, 2, 7).mean((3, 5)).flatten(2).numpy()
        control = stats.numpy()[:, :, mask].mean(-1)
        require(all(np.isfinite(v).all() for v in [g, quadrants, control, logits]), 'Nonfinite output')
        delta = None
        if ref is not None:
            delta = float(np.max(np.abs(ref - logits)))
            require(delta <= 1e-5, 'Original scores changed')
            for t in rec['thresholds'].values():
                require(np.array_equal(ref > t['threshold'], logits > t['threshold']), 'Decision mismatch')
        np.savez(file, indices=idx.numpy(), logits=logits, G=g, quadrants=quadrants, control=control, mask=mask)
        return dict(max_abs_delta=delta, mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                    uuid=uuid, gpu_seconds=elapsed, peak_allocated_bytes=peak)

    info, status = publish(dest, key, produce)
    print(json.dumps(dict(path=str(dest), status=status, **info), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='action', required=True)
    orig = cmd.add_parser('original')
    orig.add_argument('seed', type=int)
    orig.add_argument('arm', choices=ARMS)
    orig.add_argument('split', choices=PARTS)
    run = cmd.add_parser('gpu-exec')
    run.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == 'original':
        original(args.seed, args.arm, args.split)
    else:
        argv = args.argv[1:] if args.argv[:1] == ['--'] else args.argv
        require(argv, 'Missing command')
        # Replace this process and inherit the lock, including after a launcher disconnect.
        with gpu() as (_, lock):
            os.set_inheritable(lock.fileno(), True)
            os.execvp(argv[0], argv)


if __name__ == '__main__':
    main()
