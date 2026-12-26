"""Verify producer/consumer boundaries without importing either training pipeline."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
import numpy as np

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[2] / "research/records/2026-12-25-snn-event-coding/c"
CONFIG = json.loads((RECORD / "config.json").read_bytes())
DEV = "development_test"
REAL = CONFIG["real"]
HELD = tuple(CONFIG["held"])
GROUPS = (REAL, CONFIG["seen"], *HELD, CONFIG["mix"])


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def disk(path):
    space = shutil.disk_usage(path).free
    require(space >= CONFIG["min_free_gib"] * (2**30), "insufficient disk space; stop and report")
    return space


def git_id(value):
    return bool(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{7,40}", value))


def unique(values, name):
    require(len(values) == len(set(values)) and all(isinstance(s, str) and s for s in values),
            f"duplicate or empty {name}")


def source(row):
    return row['generator'] or row['real_source']


def key(row):
    return (row["sample_id"], row["ancestor_id"], row["expected_sha256"], row["label"],
            row["generator"] or "", row["real_source"] or "")


def original(path):
    require(sha(path) == CONFIG["source_sha256"], "wrong original N3 manifest")
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(data) == 38044, "incomplete original N3 manifest")
    for k in ("sample_id", "ancestor_id", "expected_sha256"):
        unique([row[k] for row in data], k)
    return {row['sample_id']: key(row) for row in data}


def verify_rows(rows, view, n3, clean=None, sizes=None):
    for k in ("sample_id", "ancestor_id", "expected_sha256"):
        unique([row[k] for row in rows], k)
    by_id = {}
    c = Counter()
    for r in rows:
        sid = r['sample_id']
        sp, y = r["split"], r["label"]
        require(key(r) == n3.get(sid) and r['condition'] == view, "media/label/source/condition mismatch")
        require(type(y) is int and y in (0, 1) and source(r) in GROUPS and
                ((y == 0 and not r['generator'] and r['real_source'] == REAL) or
                 (y == 1 and not r['real_source'] and r['generator'] != REAL)), "invalid role")
        if view == 'clean':
            require(sp in ('train', 'calibration', DEV), "unexpected split")
            require(sp == DEV or (source(r) in (REAL, CONFIG['seen']) and
                    (sp != 'calibration' or y == 0)), "training leak or non-real calibration")
        else:
            require(sp == DEV and sid in clean and clean[sid]["split"] == DEV and key(clean[sid]) == key(r),
                    f"{view} mismatch with clean development rows")
        by_id[sid] = r
        c[sp, source(r)] += 1
    if view == 'clean':
        actual = dict(train_real=c['train',REAL], train_fake=c['train', CONFIG['seen']],
                      calibration=c['calibration', REAL], dev_real=c[DEV,REAL], dev_seen=c[DEV,CONFIG['seen']])
        require(actual == (sizes or CONFIG["counts"]), f"unexpected split counts: {actual}")
    require(c[DEV,REAL] and any(c[DEV,g] for g in HELD), "missing real or unseen development samples")
    return by_id


def check_seal(path, ready):
    require(ready['verified'] is True and git_id(ready['commit']) and sha(path) == ready['sha256'],
            f"unverified or corrupt file: {path.name}")


def read_cache(data, view, n3, clean):
    import torch
    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'] == '', "GPU must be hidden")
    path = data / f"{view}.pt"
    ready = json.loads((data / f"{view}.ready.json").read_bytes())
    check_seal(path, ready)
    pack = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    rows = pack['rows']
    require(isinstance(rows, list) and len(rows) == ready['n'], "cache row count")
    for field, shape in (("residual", (8, 7, 14, 14)), ("video", (512,)), ("trajectory", (16,))):
        x = pack[field]
        require(tuple(x.shape) == (len(rows), *shape) and x.dtype == torch.float32 and
                all(torch.isfinite(b).all().item() for b in x.split(256)), f"{view}: invalid {field}")
    require(not torch.count_nonzero(pack['residual'][:, 0]).item(), "nonzero initial residual")
    index = verify_rows(rows, view, n3, clean)
    cols = []
    for part in pack["residual"].split(256):
        grid = part.flatten(3).double()
        cols.append(torch.cat([grid.mean(-1), grid.std(-1, unbiased=False)], -1).flatten(1).numpy())
    features = {"semantic": pack["video"].double().numpy(), "statistics": np.concatenate(cols)}
    return index, features, {k: ready[k] for k in ('n', 'sha256', 'commit')}


def read_endpoint(folder, seed, arm, view, ids, seals, checkpoint=None):
    """Align logits by ID only after checking both data and prediction seals."""
    meta = json.loads((folder / f'{view}.ready.json').read_bytes())
    path = folder / f'{view}.npz'
    check_seal(path, meta)
    require((meta['seed'], meta['arm'], meta["steps"]) == (seed, arm, CONFIG["steps"]),
            "endpoint seed/arm/update count")
    require(meta['cache_sha256'] == seals[view]['sha256'] and meta['clean_sha256'] == seals['clean']['sha256'],
            "predictions for a different cache")
    if 'view' in meta:
        require(meta['view'] == view, "endpoint view")
    if checkpoint is not None:
        require(meta.get('checkpoint_sha256') == checkpoint,
                "mixed inference checkpoints or missing checkpoint seal")
    with np.load(path, allow_pickle=False) as z:
        samples, values = z['sample_id'], z['logit']
    require(samples.dtype.kind == "U" and samples.ndim == values.ndim == 1 and
            values.shape == samples.shape and
            values.dtype == np.float32 and np.isfinite(values).all(), "endpoint types/shape/numeric")
    unique(samples.tolist(), "scored sample")
    require(set(samples.tolist()) == set(ids), "wrong scored population")
    positions = {sid: i for i, sid in enumerate(samples.tolist())}
    out = values[[positions[sid] for sid in ids]].astype(np.float64)
    return out, {k: meta[k] for k in ("sha256","commit","steps","checkpoint_sha256") if k in meta}


def fit(x, y, settings=None):
    """Mean logistic loss + lambda/2 ||w||². Last coefficient is an unpenalized intercept."""
    params = settings or CONFIG["references"]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    require(x.ndim == 2 and y.shape == (len(x),) and set(y) == {0.,1.} and np.isfinite(x).all(),
            "invalid reference training examples")
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), params['std_floor'])
    data = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    reg = np.r_[np.full(x.shape[1], params["L2_mean_bce"]), 0.]
    w = np.zeros(len(reg))

    def fun(v):
        margin = data @ v
        return float(np.mean(np.logaddexp(0., margin) - y * margin) + 0.5 * (v * reg @ v))

    for iteration in range(params["newton_max_iter"] + 1):
        margin = data @ w
        p = np.exp(-np.logaddexp(0., -margin))
        loss = float(np.mean(np.logaddexp(0., margin) - y * margin) + 0.5 * (w * reg @ w))
        grad = data.T @ (p - y) / len(data) + reg * w
        err = float(np.max(np.abs(grad)))
        if err <= params["max_gradient"]:
            require(np.isfinite(w).all() and math.isfinite(loss), "invalid reference fit")
            return (mean, scale, w), dict(iterations=iteration, max_abs_grad=err, loss=loss)
        if iteration == params["newton_max_iter"]:
            break
        hessian = (data.T * (p * (1. - p))) @ data / len(data) + np.diag(reg)
        step = np.linalg.solve(hessian, grad)
        rate, before = 1., loss
        while fun(w - rate * step) > before - 1e-4 * rate * float(step @ grad):
            rate *= 0.5
            require(rate >= 2.**-40, "reference line search failed")
        w -= rate * step
    raise ValueError("unconverged reference")


def score(features, model):
    mean, scale, w = model
    logits = ((features - mean) / scale) @ w[:-1] + w[-1]
    require(np.isfinite(logits).all(), "nonfinite reference")
    return logits
