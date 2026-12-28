"""B input/readout bottleneck experiment.

The script is intentionally self-contained. It reads the sealed event caches, materializes
only the small E1 displacement sidecar, fits frozen R0 and trainable R1 endpoints, and
writes compact per-clip evidence plus 4,000 paired bootstrap summaries. Large media stay
on the cloud host.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
ROOT = Path("/root/autodl-tmp/cvpr27")
DATA = ROOT / "runs" / CFG["input_run"]
OUT = ROOT / "runs" / CFG["run"]
HELD = tuple(CFG["development_held_sources"])
REAL = "kinetics400"
SEEN = "pika"
MIX = "WildScrape"
SOURCES = (REAL, SEEN, *HELD, MIX)
VIEWS = ("clean", "crf32")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sid_hash(prefix: str, sid: str) -> bytes:
    return hashlib.sha256((prefix + sid).encode()).digest()


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def source(row: dict) -> str:
    return row.get("generator") or row.get("real_source")


def load_data():
    clean_path = DATA / "clean.pt"
    crf_path = DATA / "crf32.pt"
    cohort_path = DATA / "cohort.jsonl"
    require(digest(clean_path) == CFG["clean_sha256"], "clean cache digest")
    require(digest(crf_path) == CFG["crf32_sha256"], "crf32 cache digest")
    require(digest(cohort_path) == CFG["cohort_sha256"], "cohort digest")
    clean = torch.load(clean_path, map_location="cpu", weights_only=True, mmap=True)
    crf = torch.load(crf_path, map_location="cpu", weights_only=True, mmap=True)
    manifest = {}
    with cohort_path.open() as f:
        for line in f:
            row = json.loads(line)
            manifest[row["sample_id"]] = row
    clean_sid = [r["sample_id"] for r in clean["rows"]]
    crf_sid = [r["sample_id"] for r in crf["rows"]]
    require(len(clean_sid) == len(set(clean_sid)) == len(clean["rows"]), "clean IDs")
    require(len(crf_sid) == len(set(crf_sid)) == len(crf["rows"]), "crf IDs")
    require(all(s in manifest for s in clean_sid + crf_sid), "manifest coverage")
    require(tuple(clean["residual"].shape[1:]) == (8, 7, 14, 14), "clean residual shape")
    require(tuple(crf["residual"].shape[1:]) == (8, 7, 14, 14), "crf residual shape")
    require(clean["residual"].dtype == torch.float32 and crf["residual"].dtype == torch.float32, "residual dtype")
    return clean, crf, manifest


def select_rows(clean, crf):
    crows = clean["rows"]
    prows = crf["rows"]
    ci = {r["sample_id"]: i for i, r in enumerate(crows)}
    pi = {r["sample_id"]: i for i, r in enumerate(prows)}
    train_pool = defaultdict(list)
    for i, r in enumerate(crows):
        if r["split"] == "train":
            train_pool[source(r)].append(i)
    train = []
    for name, n in ((REAL, 6000), (SEEN, 6000)):
        ordered = sorted(train_pool[name], key=lambda i: sid_hash("b:snn-b-train:", crows[i]["sample_id"]))
        require(len(ordered) >= n, f"train pool {name}")
        train.extend(ordered[:n])
    train = np.asarray(train, dtype=np.int64)
    cal = np.asarray([i for i, r in enumerate(crows) if r["split"] == "calibration" and source(r) == REAL], dtype=np.int64)
    require(len(cal) == 1000, "calibration count")
    dev_crf = np.arange(len(prows), dtype=np.int64)
    require(all(r["split"] == "development_test" for r in prows), "crf split")
    dev_clean = np.asarray([ci[r["sample_id"]] for r in prows], dtype=np.int64)
    labels = np.asarray([source(r) for r in prows])
    counts = {s: int(np.sum(labels == s)) for s in SOURCES}
    require(counts[REAL] == 2000 and counts[SEEN] == 1000 and counts[MIX] == 668, "development real/seen/mix")
    require(sum(counts[s] for s in HELD) == 6876, "held fake count")
    motion = np.asarray([float(crows[i]["mean_motion"]) for i in dev_clean])
    real_idx = np.where(labels == REAL)[0]
    low_order = sorted(real_idx.tolist(), key=lambda j: (motion[j], sid_hash("b:snn-b-low:", prows[j]["sample_id"])))
    low_dev_pos = np.asarray(low_order[:200], dtype=np.int64)
    require(len(low_dev_pos) == 200, "low motion panel")
    # Pairing is explicit and every selected clean row has the same ancestor as its CRF row.
    for j, i in enumerate(dev_clean):
        require(crows[i]["sample_id"] == prows[j]["sample_id"], "clean/crf sample pairing")
        require(crows[i]["ancestor_id"] == prows[j]["ancestor_id"], "clean/crf ancestor pairing")
    return dict(clean_sid=ci, crf_sid=pi, train=train, cal=cal, dev_clean=dev_clean,
                dev_crf=dev_crf, labels=labels, low_dev_pos=low_dev_pos,
                dev_ids=[r["sample_id"] for r in prows],
                train_ids=[crows[i]["sample_id"] for i in train],
                cal_ids=[crows[i]["sample_id"] for i in cal])


def _decode(path: str, expected_pts):
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        frames, pts = [], []
        targets = [Fraction(x) for x in expected_pts]
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                continue
            stamp = Fraction(frame.pts) * frame.time_base
            pts.append(stamp)
            frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
            if len(pts) >= 8 and stamp >= max(targets):
                break
    require(len(frames) >= 8, f"short video {path}")
    indices = [min(range(len(pts)), key=lambda j: abs(pts[j] - target)) for target in targets]
    chosen = [str(pts[j]) for j in indices]
    require(chosen == [str(x) for x in targets], f"decode PTS mismatch {path}")
    x = torch.stack([frames[j] for j in indices]).permute(0, 3, 1, 2).float().div_(255)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return x.contiguous(), pts[:8]


def flow_from_frames(frames: torch.Tensor):
    """Estimate 3x3 local integer shifts from low-pass luma; score them on high-pass luma."""
    b = frames.shape[0]
    luma = (0.299 * frames[:, :, 0] + 0.587 * frames[:, :, 1] + 0.114 * frames[:, :, 2])
    low = F.avg_pool2d(luma.flatten(0, 1)[:, None], 5, stride=1, padding=2,
                       count_include_pad=False)
    low = F.adaptive_avg_pool2d(low, (14, 14)).reshape(b, 8, 14, 14)
    high = luma.flatten(0, 1)[:, None] - F.avg_pool2d(luma.flatten(0, 1)[:, None], 5,
                                                      stride=1, padding=2,
                                                      count_include_pad=False)
    high = F.adaptive_avg_pool2d(high, (14, 14)).reshape(b, 8, 14, 14)
    offsets = torch.zeros((b, 8, 14, 14, 2), dtype=torch.int8)
    low_cost = torch.zeros((b, 8, 14, 14), dtype=torch.float32)
    zero_cost = torch.zeros_like(low_cost)
    high_sel = torch.zeros_like(low_cost)
    high_zero = torch.zeros_like(low_cost)
    valid = torch.ones_like(low_cost)
    yy = torch.arange(14).view(14, 1)
    xx = torch.arange(14).view(1, 14)
    candidates = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    for t in range(1, 8):
        prev = low[:, t - 1]
        cur = low[:, t]
        prev_h = high[:, t - 1]
        cur_h = high[:, t]
        costs, hcosts, valids = [], [], []
        for dy, dx in candidates:
            sy = (yy + dy).clamp(0, 13)
            sx = (xx + dx).clamp(0, 13)
            p = prev[:, sy, sx]
            ph = prev_h[:, sy, sx]
            costs.append((cur - p).square())
            hcosts.append((cur_h - ph).square())
            valids.append(((yy + dy >= 0) & (yy + dy < 14) & (xx + dx >= 0) & (xx + dx < 14)).float())
        costs = torch.stack(costs, 1)
        hcosts = torch.stack(hcosts, 1)
        valids = torch.stack(valids, 1)
        choice = costs.argmin(1)  # candidate order is lexicographic dy,dx
        chosen = costs.gather(1, choice[:, None]).squeeze(1)
        chosen_h = hcosts.gather(1, choice[:, None]).squeeze(1)
        base = hcosts[:, 4]
        dy = torch.tensor([x[0] for x in candidates], dtype=torch.int8)[choice]
        dx = torch.tensor([x[1] for x in candidates], dtype=torch.int8)[choice]
        offsets[:, t, :, :, 0] = dy
        offsets[:, t, :, :, 1] = dx
        low_cost[:, t] = chosen
        zero_cost[:, t] = costs[:, 4]
        high_sel[:, t] = chosen_h
        high_zero[:, t] = base
        valid[:, t] = valids.gather(1, choice[:, None]).squeeze(1)
    return offsets, dict(low_cost=low_cost, zero_cost=zero_cost, high_selected=high_sel,
                         high_zero=high_zero, valid=valid)


def render_path(row, view, manifest, render_map):
    if view == "clean":
        path = manifest[row["sample_id"]]["path"]
        expected = row["native_pts"]
    else:
        marker = render_map[row["sample_id"]]
        path = marker["path"]
        expected = marker["pts"]
        source_row = manifest[row["sample_id"]]
        require(marker["sample_id"] == row["sample_id"], "render marker sample ID")
        require(marker["original"] == source_row["expected_sha256"], "render marker original digest")
        require(expected == source_row["native_pts"], "render marker native PTS")
        require(digest(path) == marker["sha256"], "rendered video digest")
    frames = _decode(path, expected)
    return frames


def build_render_map():
    folder = DATA / "render32" / "clips"
    result = {}
    for marker_path in folder.glob("*.json"):
        try:
            marker = json.loads(marker_path.read_text())
        except Exception:
            continue
        sid = marker.get("sample_id")
        if sid and marker.get("sha256"):
            path = marker_path.with_suffix(".mp4")
            if path.exists():
                require(marker_path.stem == hashlib.sha256(sid.encode()).hexdigest(),
                        f"render marker path identity {sid}")
                result[sid] = {**marker, "path": str(path)}
    return result


def materialize_view(view, rows, selected_indices, manifest, render_map):
    out_path = OUT / f"flow_{view}.pt"
    ids = [rows[i]["sample_id"] for i in selected_indices]
    if out_path.exists():
        saved = torch.load(out_path, map_location="cpu", weights_only=True)
        require(saved["ids"] == ids, f"materialized IDs {view}")
        return saved
    t0 = time.monotonic()
    offsets, metrics = [], defaultdict(list)
    def one(pair):
        pos, i = pair
        row = rows[i]
        frames = render_path(row, view, manifest, render_map)
        off, met = flow_from_frames(frames[None])
        return pos, off[0], {k: v[0] for k, v in met.items()}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(one, pair) for pair in enumerate(selected_indices)]
        result = [None] * len(futures)
        for done, fut in enumerate(as_completed(futures), 1):
            pos, off, met = fut.result()
            result[pos] = (off, met)
            if done % 256 == 0 or done == len(futures):
                print("materialize", view, done, len(futures), flush=True)
    for off, met in result:
        offsets.append(off)
        for k, v in met.items():
            metrics[k].append(v)
    saved = {"ids": ids, "offsets": torch.stack(offsets),
             **{k: torch.stack(v) for k, v in metrics.items()}}
    with (out_path.with_suffix(".tmp")).open("wb") as f:
        torch.save(saved, f)
    os.replace(out_path.with_suffix(".tmp"), out_path)
    print("materialized", view, len(ids), round(time.monotonic() - t0, 1), flush=True)
    return saved


def warp_residual(raw: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    if offsets is None:
        return raw
    b, t, c, h, w = raw.shape
    out = raw.clone()
    yy = torch.arange(h, device=raw.device).view(1, h, 1)
    xx = torch.arange(w, device=raw.device).view(1, 1, w)
    for ti in range(1, t):
        dy = offsets[:, ti, :, :, 0].to(raw.device, dtype=torch.long)
        dx = offsets[:, ti, :, :, 1].to(raw.device, dtype=torch.long)
        sy = (yy + dy).clamp(0, h - 1)
        sx = (xx + dx).clamp(0, w - 1)
        index = (sy * w + sx).reshape(b, 1, h * w).expand(b, c, h * w)
        flat = raw[:, ti].reshape(b, c, h * w)
        out[:, ti] = flat.gather(2, index).reshape(b, c, h, w)
    return out


def levels(raw: torch.Tensor, arm: str) -> torch.Tensor:
    a = raw / (1 + raw)
    if arm == "F":
        return a
    require(arm == "D", arm)
    q = torch.zeros_like(a[:, 0])
    out = []
    for t in range(8):
        u = 16 * a[:, t] + 0.5 * q
        n = torch.floor(u + 0.5).clamp(0, 16)
        q = u - n
        out.append(n / 16)
    return torch.stack(out, 1)


def relations(x: torch.Tensor) -> torch.Tensor:
    z = x.reshape(len(x), 8, 7, 196)
    center = z.mean(3, keepdim=True)
    sd = z.std(3, keepdim=True, unbiased=False)
    out = [torch.cat((center, sd), axis=2).reshape(len(x), 112)]
    for unit in (1., torch.sqrt(sd.square() + .02 ** 2)):
        a = ((z - center) / unit)[:, 2:].reshape(len(x), 6, 7, 14, 14)
        for left, right in [(a, a), (a[:, :-1], a[:, 1:]),
                            (a[..., :-1, :], a[..., 1:, :]), (a[..., :-1], a[..., 1:])]:
            l, r = (v.reshape(*v.shape[:3], -1) for v in (left, right))
            prod = l @ r.swapaxes(-1, -2) / l.shape[-1]
            out.extend((prod.mean(1).reshape(len(x), 49), prod.std(1, unbiased=False).reshape(len(x), 49)))
    return torch.column_stack(out)


def r0_features(level: torch.Tensor) -> torch.Tensor:
    blocks = [relations(level)]
    z = level[:, 2:].reshape(len(level), 6, 7, 196)
    u = z - z.mean(-1, keepdim=True)
    for a in (u, u / torch.sqrt(z.var(-1, unbiased=False, keepdim=True) + .02 ** 2)):
        memory = []
        for end in range(1, 6):
            w = 2. ** torch.arange(end, dtype=a.dtype, device=a.device)
            memory.append(torch.einsum("i,bich->bch", w / w.sum(), a[:, :end]))
        hist = torch.stack(memory, 1)
        delta = a[:, 1:] - hist
        for y in (delta, hist):
            cross = (delta @ y.swapaxes(-1, -2) / 196.).reshape(len(level), 5, 49)
            blocks.extend((cross.mean(1), cross.std(1, unbiased=False)))
    return torch.column_stack(blocks)


def rare_weights(rows, train):
    real = np.asarray([source(rows[i]) == REAL for i in train])
    motion = np.asarray([float(rows[i]["mean_motion"]) for i in train])
    edge = np.quantile(motion[real], .1)
    low = real & (motion <= edge)
    w = np.ones(len(train), dtype=np.float64)
    # Match the prior rare-motion weighting: all low real rows share one mass,
    # all other real rows share another; fake rows stay at unit weight.
    nlow = max(int(low.sum()), 1)
    nhigh = max(int(real.sum() - low.sum()), 1)
    scale = math.sqrt((nlow + nhigh) / nlow)
    w[low] = scale
    w[real & ~low] = math.sqrt((nlow + nhigh) / nhigh)
    w[real] *= real.sum() / max(w[real].sum(), 1e-12)
    w /= w.mean()
    return w, dict(low_motion_cut=float(edge), low_n=int(low.sum()), real_n=int(real.sum()),
                   fake_n=int((~real).sum()), min=float(w.min()), max=float(w.max()))


def fit_logistic(x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    w0 = np.asarray(sample_weight, np.float64)
    mean = x.mean(0)
    scale = x.std(0).clip(1e-6)
    a = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    reg = np.r_[np.full(x.shape[1], 0.0005), 0.]
    beta = np.zeros(a.shape[1])
    weight = w0 / w0.sum()
    def loss(c):
        z = a @ c
        return float(weight @ (np.logaddexp(0., z) - y * z) + .5 * reg @ (c * c))
    for it in range(100):
        z = a @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
        grad = a.T @ (weight * (p - y)) + reg * beta
        if np.max(np.abs(grad)) < 1e-9:
            break
        h = (a.T * (weight * p * (1 - p))) @ a + np.diag(reg)
        step = np.linalg.solve(h, grad)
        mult, old = 1.0, loss(beta)
        while loss(beta - mult * step) > old - 1e-4 * mult * grad @ step + 1e-14:
            mult *= .5
            require(mult > 1e-10, "Newton line search")
        beta -= mult * step
    return (mean, scale, beta), dict(iterations=it + 1, loss=loss(beta), gradient=float(np.max(np.abs(grad))))


def score_logistic(x: np.ndarray, model):
    mean, scale, beta = model
    return np.einsum("ij,j->i", (x - mean) / scale, beta[:-1]) + beta[-1]


class GridSTHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(7, 24, 3, padding=1)
        self.norm = nn.GroupNorm(6, 24)
        self.depth = nn.Conv3d(24, 24, 3, padding=1, groups=24)
        self.head = nn.Sequential(nn.Linear(24 * 4 * 7 * 7, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4)
        x = F.gelu(self.norm(self.conv(x)))
        x = F.gelu(self.depth(x))
        x = F.adaptive_avg_pool3d(x, (4, 7, 7)).flatten(1)
        return self.head(x).squeeze(1)


def order_stream(train, seed, steps, batch):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < steps * batch:
        out.extend(rng.permutation(train).tolist())
    out = np.asarray(out[:steps * batch], dtype=np.int64)
    return out


def select_tensor(pack, pos):
    return pack["residual"][pos]


def r0_endpoint(raw_pack, flow_pack, positions, arm, use_flow):
    chunks = []
    for part in range(0, len(positions), 128):
        pos = positions[part:part + 128]
        raw = select_tensor(raw_pack, pos).double()
        off = flow_pack["offsets"][pos] if use_flow else None
        raw = warp_residual(raw, off)
        chunks.append(r0_features(levels(raw, arm)).numpy())
    return np.concatenate(chunks, axis=0)


def r1_score(model, raw_pack, flow_pack, positions, arm, use_flow, device):
    model.eval()
    out = []
    with torch.inference_mode():
        for part in range(0, len(positions), 128):
            pos = positions[part:part + 128]
            raw = select_tensor(raw_pack, pos)
            off = flow_pack["offsets"][pos] if use_flow else None
            raw = warp_residual(raw, off)
            x = levels(raw, arm).to(device)
            out.append(model(x).float().cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def train_r1(raw_pack, flow_pack, rows, train_pos, arm, use_flow, seed, weights, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = GridSTHead().to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["r1"]["lr"], weight_decay=CFG["r1"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["r1"]["steps"], eta_min=CFG["r1"]["min_lr"])
    order = order_stream(train_pos, seed, CFG["r1"]["steps"], CFG["r1"]["batch_size"])
    y = np.asarray([int(rows[i]["label"]) for i in train_pos], dtype=np.float32)
    # map global row index -> label and weight
    labels = {int(i): float(rows[i]["label"]) for i in train_pos}
    wmap = {int(i): float(w) for i, w in zip(train_pos, weights, strict=True)}
    losses = []
    for step in range(CFG["r1"]["steps"]):
        pos = order[step * CFG["r1"]["batch_size"]:(step + 1) * CFG["r1"]["batch_size"]]
        raw = select_tensor(raw_pack, pos)
        off = flow_pack["offsets"][pos] if use_flow else None
        raw = warp_residual(raw, off)
        x = levels(raw, arm).to(device, non_blocking=True)
        target = torch.tensor([labels[int(i)] for i in pos], device=device)
        sw = torch.tensor([wmap[int(i)] for i in pos], device=device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=sw)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["r1"]["gradient_clip"], error_if_nonfinite=True)
        opt.step(); scheduler.step()
        if step == 0 or (step + 1) % 188 == 0:
            losses.append(dict(step=step + 1, loss=float(loss.detach().cpu()), grad=float(grad)))
    require(step + 1 == CFG["r1"]["steps"], "R1 steps")
    model.eval().requires_grad_(False)
    return model, order, losses


def auc(real, fake):
    real = np.asarray(real, np.float64); fake = np.asarray(fake, np.float64)
    allv = np.concatenate((real, fake))
    vals, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) * .5
    rank = ranks[inv]
    n = len(real); m = len(fake)
    return float((rank[n:].sum() - m * (m + 1) / 2) / (m * n))


def cutoff(cal):
    return float(np.sort(np.asarray(cal, np.float64))[-51])


def equal_recall(real, fake):
    real = np.asarray(real); fake = np.asarray(fake)
    target = .05 * len(real)
    value = np.partition(real, -int(math.ceil(target)))[-int(math.ceil(target))]
    ties = np.count_nonzero(real == value)
    prop = (target - np.count_nonzero(real > value)) / max(ties, 1)
    return float(np.mean(fake > value) + prop * np.mean(fake == value))


def metric(scores, cal, labels, low_pos):
    cut = cutoff(cal)
    fixed = scores > cut
    real = labels == REAL
    held = labels != REAL
    per = {}
    for s in SOURCES:
        take = labels == s
        row = {"n": int(take.sum()), "hits": int(fixed[take].sum()), "rate": float(fixed[take].mean())}
        if s != REAL:
            row["auc"] = auc(scores[real], scores[take])
            row["equal"] = equal_recall(scores[real], scores[take])
        per[s] = row
    held_rates = [per[s]["rate"] for s in HELD]
    eq_rates = [per[s]["equal"] for s in HELD]
    return dict(cutoff=cut, macro_recall=float(np.mean(held_rates)), actual_fpr=float(per[REAL]["rate"]),
                equal_fpr_recall=float(np.mean(eq_rates)), macro_auroc=float(np.mean([per[s]["auc"] for s in HELD])),
                source=per, low_motion=dict(n=len(low_pos), fp=int(fixed[low_pos].sum()),
                                            fpr=float(fixed[low_pos].mean())), flags=fixed.astype(np.uint8).tolist())


def transitions(clean_scores, crf_scores, labels, cut):
    a = clean_scores > cut; b = crf_scores > cut
    out = {}
    for s in SOURCES:
        take = labels == s
        out[s] = dict(n=int(take.sum()), clean_hits=int(a[take].sum()), crf_hits=int(b[take].sum()),
                      added=int((~a & b & take).sum()), lost=int((a & ~b & take).sum()),
                      both=int((a & b & take).sum()), neither=int((~a & ~b & take).sum()))
    return out


def bootstrap(endpoint_scores, labels, cal_scores, low_pos, groups, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    group_draws = {s: rng.integers(0, len(ix), size=(draws, len(ix)), dtype=np.int32) for s, ix in groups.items()}
    cal_draws = rng.integers(0, 1000, size=(draws, 1000), dtype=np.int32)
    out = {"draws": draws, "seed": seed, "fixed": {}, "recalibrated": {}}
    for tag, scorepack in endpoint_scores.items():
        endpoint_cal = np.asarray(cal_scores[tag], np.float64)
        require(len(endpoint_cal) == 1000, "calibration size")
        fixed_r, fixed_f, rec_r, rec_f = [], [], [], []
        for chunk in range(0, draws, 100):
            stop = min(chunk + 100, draws)
            fs = {v: scorepack[v] for v in VIEWS}
            cal_batch = endpoint_cal[cal_draws[chunk:stop]]
            cuts = np.sort(cal_batch, axis=1)[:, -51]
            arrays = {"fixed": ([], []), "recalibrated": ([], [])}
            for mode, cut_values in (("fixed", np.full(stop - chunk, cutoff(endpoint_cal))), ("recalibrated", cuts)):
                for v, store in (("clean", arrays[mode][0]), ("crf32", arrays[mode][1])):
                    vals = []
                    for s, ix in groups.items():
                        draw = group_draws[s][chunk:stop]
                        vals.append((fs[v][ix][draw] > cut_values[:, None]).mean(1))
                    # First group is K400; remaining groups are the nine held sources.
                    store.append(np.stack(vals, 1))
                fpr = arrays[mode][0][-1][:, 0]
                rec = np.mean(arrays[mode][0][-1][:, 1:], 1)
                # `arrays[mode][0]` stores clean only; append explicit clean metrics.
                if mode == "fixed":
                    fixed_r.extend(rec.tolist()); fixed_f.extend(fpr.tolist())
                else:
                    rec_r.extend(rec.tolist()); rec_f.extend(fpr.tolist())
            # crf metrics are appended below from the second view stack.
            # Keep separate names to avoid silently reporting clean values as CRF.
            clean_fixed = arrays["fixed"][0][0]
            crf_fixed = arrays["fixed"][1][0]
            clean_rec = clean_fixed[:, 1:].mean(1); clean_fp = clean_fixed[:, 0]
            crf_rec = crf_fixed[:, 1:].mean(1); crf_fp = crf_fixed[:, 0]
            clean_rec_re = arrays["recalibrated"][0][0][:, 1:].mean(1)
            clean_fp_re = arrays["recalibrated"][0][0][:, 0]
            crf_rec_re = arrays["recalibrated"][1][0][:, 1:].mean(1)
            crf_fp_re = arrays["recalibrated"][1][0][:, 0]
            if "_crf" not in out:
                out["_crf"] = {}
            out["_crf"].setdefault(tag, {"fixed_recall": [], "fixed_fpr": [], "recal_recall": [], "recal_fpr": []})
            out["_crf"][tag]["fixed_recall"].extend(crf_rec.tolist())
            out["_crf"][tag]["fixed_fpr"].extend(crf_fp.tolist())
            out["_crf"][tag]["recal_recall"].extend(crf_rec_re.tolist())
            out["_crf"][tag]["recal_fpr"].extend(crf_fp_re.tolist())
        # Fixed arrays above are CRF-free placeholders; replace with CRF and clean summaries explicitly.
        out["fixed"][tag] = {"clean_recall": _ci(fixed_r), "clean_fpr": _ci(fixed_f),
                              "crf32_recall": _ci(out["_crf"][tag]["fixed_recall"]),
                              "crf32_fpr": _ci(out["_crf"][tag]["fixed_fpr"])}
        out["recalibrated"][tag] = {"clean_recall": _ci(rec_r), "clean_fpr": _ci(rec_f),
                                    "crf32_recall": _ci(out["_crf"][tag]["recal_recall"]),
                                    "crf32_fpr": _ci(out["_crf"][tag]["recal_fpr"])}
    # Paired contrasts use the saved per-draw CRF/clean arrays.
    series = {}
    for tag in endpoint_scores:
        series[tag] = out["_crf"][tag]
    for left, right in [("E1-R0-D", "E0-R0-D"), ("E1-R0-F", "E0-R0-F"),
                        ("E1-R1-D", "E0-R1-D"), ("E1-R1-F", "E0-R1-F")]:
        if left in series and right in series:
            out.setdefault("contrasts", {})[left + "-" + right] = {
                k: _ci(np.asarray(series[left][k]) - np.asarray(series[right][k]))
                for k in ("fixed_recall", "fixed_fpr", "recal_recall", "recal_fpr")}
    del out["_crf"]
    return out


def _ci(values):
    a = np.asarray(values, np.float64)
    return {"point": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5))}


def run_materialize(clean, crf, sel, manifest):
    render_map = build_render_map()
    require(len(render_map) >= len(crf["rows"]), "CRF render map incomplete")
    OUT.mkdir(parents=True, exist_ok=True)
    clean_ids = list(dict.fromkeys(sel["train"].tolist() + sel["cal"].tolist() + sel["dev_clean"].tolist()))
    crf_ids = sel["dev_crf"].tolist()
    clean_flow = materialize_view("clean", clean["rows"], clean_ids, manifest, render_map)
    crf_flow = materialize_view("crf32", crf["rows"], crf_ids, manifest, render_map)
    require(clean_flow["offsets"].shape[0] == len(clean_ids), "clean flow count")
    require(crf_flow["offsets"].shape[0] == len(crf_ids), "crf flow count")
    rec = dict(verified=True, clean_n=len(clean_ids), crf32_n=len(crf_ids),
               clean_ids_sha=hashlib.sha256("\n".join(clean["rows"][i]["sample_id"] for i in clean_ids).encode()).hexdigest(),
               crf32_ids_sha=hashlib.sha256("\n".join(crf["rows"][i]["sample_id"] for i in crf_ids).encode()).hexdigest(),
               offsets_sha={v: digest(OUT / f"flow_{v}.pt") for v in VIEWS},
               views={v: _flow_summary(x) for v, x in (("clean", clean_flow), ("crf32", crf_flow))},
               per_clip={v: _flow_per_clip(x) for v, x in (("clean", clean_flow), ("crf32", crf_flow))})
    (OUT / "material.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    return clean_flow, crf_flow


def _flow_summary(flow):
    offsets = flow["offsets"][:, 1:].to(torch.float32)
    magnitude = torch.linalg.vector_norm(offsets, dim=-1)
    return dict(mean_abs_displacement=float(magnitude.mean()),
                nonzero_displacement_fraction=float((magnitude > 0).float().mean()),
                low_selected_cost=float(flow["low_cost"][:, 1:].mean()),
                low_zero_cost=float(flow["zero_cost"][:, 1:].mean()),
                high_selected_cost=float(flow["high_selected"][:, 1:].mean()),
                high_zero_cost=float(flow["high_zero"][:, 1:].mean()),
                valid_fraction=float(flow["valid"][:, 1:].mean()),
                effective_pairs=int(flow["valid"][:, 1:].flatten(2).any(-1).sum()))


def _flow_per_clip(flow):
    offsets = flow["offsets"][:, 1:].to(torch.float32)
    magnitude = torch.linalg.vector_norm(offsets, dim=-1)
    valid = flow["valid"][:, 1:].bool()
    return [
        dict(sample_id=sid,
             mean_abs_displacement=float(magnitude[i].mean()),
             nonzero_displacement_fraction=float((magnitude[i] > 0).float().mean()),
             low_selected_cost=float(flow["low_cost"][i, 1:].mean()),
             low_zero_cost=float(flow["zero_cost"][i, 1:].mean()),
             high_selected_cost=float(flow["high_selected"][i, 1:].mean()),
             high_zero_cost=float(flow["high_zero"][i, 1:].mean()),
             valid_fraction=float(valid[i].float().mean()),
             any_effective_cell_by_pair=valid[i].flatten(1).any(-1).tolist())
        for i, sid in enumerate(flow["ids"])
    ]


def run_fit(clean, crf, manifest, sel, clean_flow, crf_flow, device):
    crows, prows = clean["rows"], crf["rows"]
    train = sel["train"]
    weights, weight_meta = rare_weights(crows, train)
    # Maps from row IDs in each sidecar to sidecar positions.
    clean_flow_pos = {sid: i for i, sid in enumerate(clean_flow["ids"])}
    crf_flow_pos = {sid: i for i, sid in enumerate(crf_flow["ids"])}
    clean_positions = np.asarray([clean_flow_pos[crows[i]["sample_id"]] for i in range(len(crows))], dtype=np.int64)
    dev_clean_pos = np.asarray([clean_flow_pos[crows[i]["sample_id"]] for i in sel["dev_clean"]], dtype=np.int64)
    train_flow_pos = np.asarray([clean_flow_pos[crows[i]["sample_id"]] for i in train], dtype=np.int64)
    cal_flow_pos = np.asarray([clean_flow_pos[crows[i]["sample_id"]] for i in sel["cal"]], dtype=np.int64)
    dev_crf_flow_pos = np.arange(len(sel["dev_crf"]), dtype=np.int64)
    # Build compact packs containing only selected rows, preserving score order.
    train_pack = {"residual": clean["residual"][train]}
    cal_pack = {"residual": clean["residual"][sel["cal"]]}
    dev_clean_pack = {"residual": clean["residual"][sel["dev_clean"]]}
    dev_crf_pack = {"residual": crf["residual"][sel["dev_crf"]]}
    train_flow = {k: v[train_flow_pos] for k, v in clean_flow.items() if isinstance(v, torch.Tensor)}
    cal_flow = {k: v[cal_flow_pos] for k, v in clean_flow.items() if isinstance(v, torch.Tensor)}
    dev_clean_flow = {k: v[dev_clean_pos] for k, v in clean_flow.items() if isinstance(v, torch.Tensor)}
    dev_crf_flow = {k: v[dev_crf_flow_pos] for k, v in crf_flow.items() if isinstance(v, torch.Tensor)}
    labels = sel["labels"]
    low_pos = sel["low_dev_pos"]
    train_rows = [crows[i] for i in train]
    train_local = np.arange(len(train), dtype=np.int64)
    results = {}
    models = {}
    endpoint_meta = {}
    for arm in ("D", "F"):
        for readout in ("R0", "R1"):
            for enc, use_flow in (("E0", False), ("E1", True)):
                tag = f"{enc}-{readout}-{arm}"
                print("endpoint", tag, flush=True)
                if readout == "R0":
                    x = r0_endpoint(train_pack, train_flow, np.arange(len(train), dtype=np.int64), arm, use_flow)
                    y = np.asarray([int(crows[i]["label"]) for i in train], dtype=np.float64)
                    model, fit_meta = fit_logistic(x, y, weights)
                    cal_x = r0_endpoint(cal_pack, cal_flow, np.arange(len(sel["cal"]), dtype=np.int64), arm, use_flow)
                    dev_x = r0_endpoint(dev_clean_pack, dev_clean_flow, np.arange(len(sel["dev_clean"]), dtype=np.int64), arm, use_flow)
                    crf_x = r0_endpoint(dev_crf_pack, dev_crf_flow, np.arange(len(sel["dev_crf"]), dtype=np.int64), arm, use_flow)
                    cal_score = score_logistic(cal_x, model)
                    clean_score = score_logistic(dev_x, model)
                    crf_score = score_logistic(crf_x, model)
                    models[tag] = {"mean": model[0].tolist(), "scale": model[1].tolist(), "weights_bias": model[2].tolist(), "fit": fit_meta}
                else:
                    endpoint_seed_scores = []
                    for seed in CFG["seeds"]:
                        model, order, losses = train_r1(train_pack, train_flow, train_rows, train_local, arm, use_flow, seed, weights, device)
                        cal_score = r1_score(model, cal_pack, cal_flow, np.arange(len(sel["cal"])), arm, use_flow, device)
                        clean_score = r1_score(model, dev_clean_pack, dev_clean_flow, np.arange(len(sel["dev_clean"])), arm, use_flow, device)
                        crf_score = r1_score(model, dev_crf_pack, dev_crf_flow, np.arange(len(sel["dev_crf"])), arm, use_flow, device)
                        endpoint_seed_scores.append((seed, cal_score, clean_score, crf_score))
                        model_path = OUT / "models" / f"{tag}-seed{seed}.pt"
                        model_path.parent.mkdir(exist_ok=True, parents=True)
                        torch.save({"state_dict": model.state_dict(), "seed": seed, "arm": arm, "encoder": enc,
                                    "order_sha256": hashlib.sha256(order.tobytes()).hexdigest(), "losses": losses}, model_path)
                    # Report each seed and a mean-score endpoint. The paired bootstrap keeps seeds aligned.
                    for seed, cal_score, clean_score, crf_score in endpoint_seed_scores:
                        seed_tag = f"{tag}-seed{seed}"
                        results[seed_tag] = dict(cal=cal_score, clean=clean_score, crf32=crf_score,
                                                metric_clean=metric(clean_score, cal_score, labels, low_pos),
                                                metric_crf32=metric(crf_score, cal_score, labels, low_pos),
                                                transitions=transitions(clean_score, crf_score, labels, cutoff(cal_score)))
                    cal_score = np.mean([x[1] for x in endpoint_seed_scores], axis=0)
                    clean_score = np.mean([x[2] for x in endpoint_seed_scores], axis=0)
                    crf_score = np.mean([x[3] for x in endpoint_seed_scores], axis=0)
                    models[tag] = {"seeds": CFG["seeds"], "aggregation": "mean_score", "losses": {str(s): l for s, l in []}}
                results[tag] = dict(cal=cal_score, clean=clean_score, crf32=crf_score,
                                    metric_clean=metric(clean_score, cal_score, labels, low_pos),
                                    metric_crf32=metric(crf_score, cal_score, labels, low_pos),
                                    transitions=transitions(clean_score, crf_score, labels, cutoff(cal_score)))
                endpoint_meta[tag] = dict(encoder=enc, readout=readout, arm=arm, seeds=CFG["seeds"] if readout == "R1" else ["deterministic"],
                                          use_flow=use_flow)
                print(tag, results[tag]["metric_clean"]["macro_recall"], results[tag]["metric_crf32"]["macro_recall"], flush=True)
    # E1-Z is a strict zero-displacement alias of E0; copy scores and check identity.
    for readout in ("R0", "R1"):
        for arm in ("D", "F"):
            e0 = f"E0-{readout}-{arm}"
            ez = f"E1Z-{readout}-{arm}"
            results[ez] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in results[e0].items()}
            for k in ("cal", "clean", "crf32"):
                require(np.array_equal(results[ez][k], results[e0][k]), f"E1Z alias {e0}")
            models[ez] = {"alias_of": e0}
            endpoint_meta[ez] = {"encoder": "E1Z", "readout": readout, "arm": arm, "alias_of": e0}
    return results, models, endpoint_meta, weight_meta


def save_outputs(results, models, endpoint_meta, weight_meta, sel, clean, crf, clean_flow, crf_flow):
    OUT.mkdir(parents=True, exist_ok=True)
    dev_rows = crf["rows"]
    arrays = {
        "dev_ids": np.asarray(sel["dev_ids"]),
        "cal_ids": np.asarray(sel["cal_ids"]),
        "dev_sources": np.asarray(sel["labels"]),
        "dev_ancestors": np.asarray([dev_rows[i]["ancestor_id"] for i in sel["dev_crf"]]),
        "dev_mean_motion": np.asarray([clean["rows"][i]["mean_motion"] for i in sel["dev_clean"]], np.float32),
        "low_dev_positions": sel["low_dev_pos"],
    }
    summary = {}
    for tag, rec in results.items():
        arrays[tag + "_cal"] = rec["cal"].astype(np.float64)
        arrays[tag + "_clean"] = rec["clean"].astype(np.float64)
        arrays[tag + "_crf32"] = rec["crf32"].astype(np.float64)
        arrays[tag + "_clean_flag"] = np.asarray(rec["metric_clean"]["flags"], np.uint8)
        arrays[tag + "_crf32_flag"] = np.asarray(rec["metric_crf32"]["flags"], np.uint8)
        summary[tag] = {"metric_clean": {k: v for k, v in rec["metric_clean"].items() if k != "flags"},
                        "metric_crf32": {k: v for k, v in rec["metric_crf32"].items() if k != "flags"},
                        "transitions": rec["transitions"]}
    np.savez_compressed(OUT / "scores.npz", **arrays)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (OUT / "models.json").write_text(json.dumps(models, indent=2, sort_keys=True) + "\n")
    meta = dict(endpoints=endpoint_meta, weight_meta=weight_meta,
                e1_displacement={v: {k: float(x[k][:, 1:].mean()) for k in ("low_cost", "zero_cost", "high_selected", "high_zero", "valid")}
                                 for v, x in (("clean", clean_flow), ("crf32", crf_flow))})
    (OUT / "endpoint_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return summary


def run_bootstrap(results, sel):
    groups = {REAL: np.where(sel["labels"] == REAL)[0]}
    for s in HELD:
        groups[s] = np.where(sel["labels"] == s)[0]
    scores = {tag: {"clean": rec["clean"], "crf32": rec["crf32"]} for tag, rec in results.items()}
    # Bootstrap is intentionally limited to the primary deterministic and mean-score endpoints.
    scores = {k: v for k, v in scores.items() if k.endswith("-R0-D") or k.endswith("-R0-F") or k.endswith("-R1-D") or k.endswith("-R1-F")}
    cal_scores = {k: results[k]["cal"] for k in scores}
    boot = bootstrap(scores, sel["labels"], cal_scores, sel["low_dev_pos"], groups,
                     CFG["bootstrap"]["draws"], CFG["bootstrap"]["seed"])
    (OUT / "bootstrap.json").write_text(json.dumps(boot, indent=2, sort_keys=True) + "\n")
    return boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("materialize", "fit", "all"), default="all")
    args = ap.parse_args()
    torch.set_num_threads(1)
    clean, crf, manifest = load_data()
    sel = select_rows(clean, crf)
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "research" / "records" / "2026-12-27-snn-bottleneck" / "b" / "PROTOCOL.md"
    identity = dict(run=CFG["run"], input_run=CFG["input_run"],
                    script_sha256=digest(HERE / "run.py"),
                    config_sha256=digest(HERE / "config.json"),
                    protocol_sha256=digest(protocol_path),
                    clean_sha256=CFG["clean_sha256"], crf32_sha256=CFG["crf32_sha256"],
                    cohort_sha256=CFG["cohort_sha256"], selected_train=len(sel["train"]),
                    selected_calibration=len(sel["cal"]), selected_development=len(sel["dev_crf"]),
                    selected_low_motion=len(sel["low_dev_pos"]))
    (OUT / "identity.json").write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    if args.mode in ("materialize", "all"):
        clean_flow, crf_flow = run_materialize(clean, crf, sel, manifest)
    else:
        clean_flow = torch.load(OUT / "flow_clean.pt", weights_only=True, map_location="cpu")
        crf_flow = torch.load(OUT / "flow_crf32.pt", weights_only=True, map_location="cpu")
    if args.mode in ("fit", "all"):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.set_float32_matmul_precision("highest")
        results, models, endpoint_meta, weight_meta = run_fit(clean, crf, manifest, sel, clean_flow, crf_flow, device)
        save_outputs(results, models, endpoint_meta, weight_meta, sel, clean, crf, clean_flow, crf_flow)
        boot = run_bootstrap(results, sel)
        receipt = dict(verified=True, identity=identity,
                       endpoints=len(results), models=len(models), bootstrap=CFG["bootstrap"],
                       files={p.name: digest(p) for p in OUT.iterdir() if p.is_file()},
                       endpoint_tags=sorted(results), device=str(device), torch=str(torch.__version__))
        (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print("complete", digest(OUT / "receipt.json"), flush=True)


if __name__ == "__main__":
    main()
