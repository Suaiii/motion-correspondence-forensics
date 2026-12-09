"""12/02 只读核对：N3 评估集里，检测分数是否跟着文件格式（分辨率、帧率、码率）走。
CPU 运行，不训练检测器主体，不接触封存最终集。
用法（服务器项目根目录）：/root/miniconda3/bin/python n3_format.py <输出目录>

1. ffprobe 评估集与校准集每个文件的宽、高、帧率、码率。
2. 打分器：五种子平均的 i0d0、i1d1、ANN 参考 logit；另在缓存特征上现训两个小 MLP
   （只用残差通道统计 112 维；只用冻结 X-CLIP 片段向量 512 维），各 3 个种子取平均。
3. 逐生成器 AUROC 与该生成器文件格式的秩相关；同一生成器内按分辨率、帧率分层的 AUROC；
   同一生成器内分数与码率、像素数的秩相关；真实侧分数与码率的秩相关。
"""
import collections, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(8)
ROOT = Path("/root/autodl-tmp/cvpr27"); RUN = ROOT / "runs/r016_training_20261201/n3"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (17, 29, 43, 59, 71)
t0 = time.time()


def log(*a):
    print(*a, round(time.time() - t0), "s", flush=True)


def auc(neg, pos):
    x = np.concatenate([neg, pos]); order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx = x.argsort().argsort().astype(float); ry = y.argsort().argsort().astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


rows = [json.loads(l) for l in (RUN / "manifest.jsonl").open()]
split = np.array([r["split"] for r in rows]); label = np.array([r["label"] for r in rows])
gen = np.array([r.get("generator") or "" for r in rows])
ev = split == "development_test"; tr = split == "train"; cal = split == "calibration"
gens = sorted(set(gen[ev & (label == 1)]))


def probe(path):
    try:
        s = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,bit_rate,nb_frames:format=bit_rate,duration", "-of", "json", path], timeout=60))
        st = s["streams"][0]; n, d = st["avg_frame_rate"].split("/")
        br = st.get("bit_rate") or s.get("format", {}).get("bit_rate")
        return dict(w=int(st["width"]), h=int(st["height"]), fps=float(n) / float(d) if float(d) else float("nan"),
                    kbps=float(br) / 1000 if br else float("nan"))
    except Exception as e:  # 记为缺失，不中断
        return dict(w=0, h=0, fps=float("nan"), kbps=float("nan"), error=str(e)[:80])


need = np.flatnonzero(ev | cal)
with ThreadPoolExecutor(16) as pool:
    info = list(pool.map(probe, [rows[i]["path"] for i in need]))
fmt = {int(i): v for i, v in zip(need, info)}
log("ffprobe", len(fmt), "errors", sum("error" in v for v in info))
W = np.zeros(len(rows)); H = np.zeros(len(rows)); FPS = np.full(len(rows), np.nan); KB = np.full(len(rows), np.nan)
for i, v in fmt.items():
    W[i], H[i], FPS[i], KB[i] = v["w"], v["h"], v["fps"], v["kbps"]
PIX = W * H

scores = {}
for arm in ("i0d0", "i1d1", "ann_reference"):
    acc = np.zeros(len(rows))
    for s in SEEDS:
        acc += np.array([json.loads(l)["logit"] for l in (RUN / f"seed{s}/{arm}.jsonl").open()])
    scores[f"{arm} (5-seed mean)"] = acc / len(SEEDS)
    log("scores", arm)

data = torch.load(RUN / "features.pt", weights_only=True, map_location="cpu")
assert [r["sample_id"] for r in data["rows"]] == [r["sample_id"] for r in rows]
res, vid = data["residual"], data["video"]
stats = torch.cat((res.mean(dim=(3, 4)).flatten(1), res.std(dim=(3, 4)).flatten(1)), 1)
y = torch.tensor(label, dtype=torch.float32); tr_ids = torch.tensor(np.flatnonzero(tr))


def mlp_score(x, seeds=(0, 1, 2), epochs=10):
    mu, sd = x[tr_ids].mean(0, keepdim=True), x[tr_ids].std(0, keepdim=True).clamp_min(1e-6)
    z = (x - mu) / sd; acc = np.zeros(len(rows))
    for s in seeds:
        torch.manual_seed(s)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
        for _ in range(epochs):
            for b in tr_ids[torch.randperm(len(tr_ids))].split(64):
                opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(net(z[b]).squeeze(-1), y[b]).backward(); opt.step()
        with torch.inference_mode():
            acc += net(z).squeeze(-1).numpy()
    return acc / len(seeds)


scores["residual-statistics MLP (112-d)"] = mlp_score(stats); log("probe residual")
scores["X-CLIP-vector MLP (512-d)"] = mlp_score(vid); log("probe xclip")
np.savez_compressed(OUT / "n3_format_scores.npz", **{k.split(" ")[0]: v for k, v in scores.items()}, W=W, H=H, FPS=FPS, KB=KB)

real = ev & (label == 0)
out = dict(real_format=dict(n=int(real.sum()), resolutions=dict(collections.Counter(f"{int(a)}x{int(b)}" for a, b in zip(W[real], H[real])).most_common(4)),
                            fps=dict(collections.Counter(round(float(f), 2) for f in FPS[real]).most_common(4)),
                            kbps_quartiles=[round(float(q), 1) for q in np.nanpercentile(KB[real], [25, 50, 75])]),
           generators={}, across_generators={}, within_generator={}, real_side={})
for g in gens:
    m = ev & (gen == g)
    out["generators"][g] = dict(n=int(m.sum()), median_pixels=int(np.median(PIX[m])), median_kbps=round(float(np.nanmedian(KB[m])), 1),
                                fps=dict(collections.Counter(round(float(f), 1) for f in FPS[m]).most_common(3)),
                                auroc={k: round(auc(v[real], v[m]), 4) for k, v in scores.items()})
for k in scores:
    a = [out["generators"][g]["auroc"][k] for g in gens]
    out["across_generators"][k] = dict(macro_auroc=round(float(np.mean(a)), 4),
                                       spearman_auroc_vs_median_kbps=round(spearman(a, [out["generators"][g]["median_kbps"] for g in gens]), 3),
                                       spearman_auroc_vs_median_pixels=round(spearman(a, [out["generators"][g]["median_pixels"] for g in gens]), 3))
for g in gens:
    m = ev & (gen == g); entry = dict(strata={}, rank_correlation={})
    keys = collections.Counter((int(a), int(b), round(float(f), 1)) for a, b, f in zip(W[m], H[m], FPS[m]))
    for (w, h, f), n in keys.most_common(4):
        if n < 40:
            continue
        s = m & (W == w) & (H == h) & (np.round(FPS, 1) == f)
        entry["strata"][f"{w}x{h}@{f}fps"] = dict(n=int(s.sum()), median_kbps=round(float(np.nanmedian(KB[s])), 1),
                                                   auroc={k: round(auc(v[real], v[s]), 4) for k, v in scores.items()})
    ok = m & np.isfinite(KB) & (KB > 0)
    for k, v in scores.items():
        entry["rank_correlation"][k] = dict(score_vs_kbps=round(spearman(v[ok], KB[ok]), 3), score_vs_pixels=round(spearman(v[ok], PIX[ok]), 3))
    hi = ok & (KB >= np.nanmedian(KB[ok])); lo = ok & (KB < np.nanmedian(KB[ok]))
    entry["auroc_high_vs_low_bitrate_half"] = {k: [round(auc(v[real], v[hi]), 4), round(auc(v[real], v[lo]), 4)] for k, v in scores.items()}
    out["within_generator"][g] = entry
okr = real & np.isfinite(KB) & (KB > 0)
for k, v in scores.items():
    thr5 = np.sort(v[cal & (label == 0)])[int(np.ceil(0.95 * (cal & (label == 0)).sum())) - 1]
    terc = np.nanpercentile(KB[okr], [33.3, 66.7])
    out["real_side"][k] = dict(spearman_score_vs_kbps=round(spearman(v[okr], KB[okr]), 3),
                               fpr_at_5pct_threshold_by_bitrate_tercile=[round(float((v[okr & (KB < terc[0])] > thr5).mean()), 4),
                                                                         round(float((v[okr & (KB >= terc[0]) & (KB < terc[1])] > thr5).mean()), 4),
                                                                         round(float((v[okr & (KB >= terc[1])] > thr5).mean()), 4)])
(OUT / "n3_format.json").write_text(json.dumps(out, indent=1))
log("DONE")
