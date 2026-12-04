"""12/02 对 N3 五臂结果的只读核对。不训练检测器主体，不接触封存最终集。
在服务器项目根目录运行：/root/miniconda3/bin/python n3_check.py <输出目录>

A（CPU，读已有逐样本预测）：复算各臂宏平均 AUROC；训练集 AUROC；二因素效应；臂间与种子间的分数秩相关；
   种子集成后的臂间差及其按评估样本重采样的区间；放电率本身的区分力。
B（GPU，读已缓存的冻结特征）：
   B1 输入结构：8 个时间位置各自的像素残差均值（核对 3 fps 匹配采样下有几个位置为零）。
   B2 简单探针：只用冻结 X-CLIP 片段向量、只用 16 维轨迹统计、只用残差通道统计，各训练一个小 MLP。
   B3 置换消融：用已训练的权重，把某一路输入在评估样本之间打乱，看 AUROC 掉多少。
"""
import fcntl, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
RUN = ROOT / "runs/r016_training_20261201/n3"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (17, 29, 43, 59, 71)
ARMS = ("i0d0", "i0d1", "i1d0", "i1d1", "ann_reference")
rng = np.random.default_rng(20261202)
out = {}


def auc(neg, pos):
    x = np.concatenate([neg, pos]); order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x)); ranks[order] = np.arange(1, len(x) + 1)
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def log(*a):
    print(*a, flush=True)


# ---------------- A
t0 = time.time()
meta = None; logit = {}; rate = {}
for seed in SEEDS:
    for arm in ARMS:
        rows = [json.loads(l) for l in (RUN / f"seed{seed}/{arm}.jsonl").open()]
        if meta is None:
            meta = dict(split=np.array([r["split"] for r in rows]), label=np.array([r["label"] for r in rows]),
                        gen=np.array([r["generator"] or "" for r in rows]), ids=[r["sample_id"] for r in rows],
                        pts={})
            for r in rows:
                key = (r["split"], r["generator"] or r["real_source"])
                meta["pts"].setdefault(key, r["pts_seconds"])
        assert [r["sample_id"] for r in rows[:50]] == meta["ids"][:50] and len(rows) == len(meta["ids"])
        logit[(seed, arm)] = np.array([r["logit"] for r in rows])
        rate[(seed, arm)] = np.array([np.mean(r["input_rate"]) for r in rows])
        thr = rows[0]["threshold"]
        if seed == 17:
            out.setdefault("threshold_seed17", {})[arm] = thr
    log("loaded seed", seed, round(time.time() - t0), "s")
split, label, gen = meta["split"], meta["label"], meta["gen"]
ev = split == "development_test"; tr = split == "train"
real_ev = ev & (label == 0); gens = sorted(set(gen[ev & (label == 1)]))
out["counts"] = dict(eval_real=int(real_ev.sum()), eval_fake={g: int((ev & (gen == g)).sum()) for g in gens},
                     train_real=int((tr & (label == 0)).sum()), train_fake=int((tr & (label == 1)).sum()))
out["example_pts"] = {f"{k[0]}/{k[1]}": v for k, v in meta["pts"].items()}


def macro(score, mask_real=real_ev):
    return float(np.mean([auc(score[mask_real], score[ev & (gen == g)]) for g in gens]))


M = {(s, a): macro(logit[(s, a)]) for s in SEEDS for a in ARMS}
out["macro_auroc"] = {a: dict(per_seed=[round(M[(s, a)], 4) for s in SEEDS], mean=round(float(np.mean([M[(s, a)] for s in SEEDS])), 4),
                              sd=round(float(np.std([M[(s, a)] for s in SEEDS], ddof=1)), 4)) for a in ARMS}
out["train_auroc"] = {a: round(float(np.mean([auc(logit[(s, a)][tr & (label == 0)], logit[(s, a)][tr & (label == 1)]) for s in SEEDS])), 4) for a in ARMS}
out["per_generator_seed_mean"] = {g: {a: round(float(np.mean([auc(logit[(s, a)][real_ev], logit[(s, a)][ev & (gen == g)]) for s in SEEDS])), 4)
                                      for a in ARMS} for g in gens}
eff = {"discrete | integrate=1": ("i1d1", "i1d0"), "discrete | integrate=0": ("i0d1", "i0d0"),
       "integrate | discrete=0": ("i1d0", "i0d0"), "integrate | discrete=1": ("i1d1", "i0d1"),
       "i1d1 - ann_reference": ("i1d1", "ann_reference"), "i1d1 - i0d0": ("i1d1", "i0d0")}
out["effects_per_seed"] = {}
for name, (a, b) in eff.items():
    d = np.array([M[(s, a)] - M[(s, b)] for s in SEEDS])
    out["effects_per_seed"][name] = dict(per_seed=[round(float(x), 4) for x in d], mean=round(float(d.mean()), 4),
                                         sd=round(float(d.std(ddof=1)), 4), positive=int((d > 0).sum()),
                                         t=round(float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), 2))
inter = np.array([(M[(s, "i1d1")] - M[(s, "i1d0")]) - (M[(s, "i0d1")] - M[(s, "i0d0")]) for s in SEEDS])
out["effects_per_seed"]["interaction"] = dict(per_seed=[round(float(x), 4) for x in inter], mean=round(float(inter.mean()), 4),
                                              sd=round(float(inter.std(ddof=1)), 4), positive=int((inter > 0).sum()))


def spearman(x, y):
    rx = x.argsort().argsort().astype(float); ry = y.argsort().argsort().astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


four = ARMS[:4]
between_arm = [spearman(logit[(s, a)][ev], logit[(s, b)][ev]) for s in SEEDS for i, a in enumerate(four) for b in four[i + 1:]]
between_seed = [spearman(logit[(s, a)][ev], logit[(t, a)][ev]) for a in four for i, s in enumerate(SEEDS) for t in SEEDS[i + 1:]]
arm_ann = [spearman(logit[(s, "i1d1")][ev], logit[(s, "ann_reference")][ev]) for s in SEEDS]
out["score_rank_correlation_eval"] = dict(between_matched_arms_same_seed=round(float(np.mean(between_arm)), 4),
                                          between_seeds_same_arm=round(float(np.mean(between_seed)), 4),
                                          i1d1_vs_ann_same_seed=round(float(np.mean(arm_ann)), 4))
ens = {a: np.mean([logit[(s, a)] for s in SEEDS], axis=0) for a in ARMS}
out["seed_ensemble_macro_auroc"] = {a: round(macro(ens[a]), 4) for a in ARMS}
idx_real = np.flatnonzero(real_ev); idx_gen = {g: np.flatnonzero(ev & (gen == g)) for g in gens}
boot = {k: [] for k in ("i1d1-i1d0", "i1d1-i0d0", "i1d1-ann_reference")}
for _ in range(300):
    r = rng.choice(idx_real, len(idx_real)); f = {g: rng.choice(v, len(v)) for g, v in idx_gen.items()}
    m = {a: np.mean([auc(ens[a][r], ens[a][f[g]]) for g in gens]) for a in ARMS}
    for k in boot:
        a, b = k.split("-"); boot[k].append(m[a] - m[b])
out["seed_ensemble_difference_bootstrap95"] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in boot.items()}
out["input_rate"] = {a: dict(real_mean=round(float(rate[(17, a)][real_ev].mean()), 4), fake_mean=round(float(rate[(17, a)][ev & (label == 1)].mean()), 4),
                             macro_auroc_of_rate=round(macro(rate[(17, a)]), 4)) for a in ARMS}
(OUT / "n3_check_A.json").write_text(json.dumps(out, indent=1))
log("A done", round(time.time() - t0), "s")

# ---------------- B
locks = [open(ROOT / "runs/prelim_gpu.lock", "w"), open(ROOT / "runs/r016_training_20261201/gpu.lock", "w")]
for l in locks:
    fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB)
dev = "cuda"
data = torch.load(RUN / "features.pt", weights_only=True, map_location="cpu")
assert [r["sample_id"] for r in data["rows"][:50]] == meta["ids"][:50]
res, vid, trj = data["residual"], data["video"], data["trajectory"]
log("features", tuple(res.shape), tuple(vid.shape), tuple(trj.shape))
B = {}
B["pixel_residual_mean_by_time_position"] = [round(float(res[:4000, t, :5].mean()), 4) for t in range(res.shape[1])]
B["semantic_channel_mean_by_time_position"] = [round(float(res[:4000, t, 5:].mean()), 4) for t in range(res.shape[1])]
tr_t, ev_t = torch.tensor(tr), torch.tensor(ev); y = torch.tensor(label, dtype=torch.float32)


def probe(x, name, epochs=10, lr=1e-3, seeds=(0, 1, 2)):
    mu, sd = x[tr_t].mean(0, keepdim=True), x[tr_t].std(0, keepdim=True).clamp_min(1e-6)
    z = ((x - mu) / sd).to(dev); res_ = []
    for s in seeds:
        torch.manual_seed(s)
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        ids = tr_t.nonzero().flatten().to(dev)
        for _ in range(epochs):
            for b in ids[torch.randperm(len(ids), device=dev)].split(64):
                opt.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(net(z[b]).squeeze(-1), y[b.cpu()].to(dev)).backward(); opt.step()
        with torch.inference_mode():
            sc = net(z).squeeze(-1).cpu().numpy()
        res_.append((macro(sc), auc(sc[tr & (label == 0)], sc[tr & (label == 1)])))
    B.setdefault("probes", {})[name] = dict(dim=int(z.shape[1]), eval_macro_auroc=round(float(np.mean([r[0] for r in res_])), 4),
                                            train_auroc=round(float(np.mean([r[1] for r in res_])), 4))
    log("probe", name, B["probes"][name])


pix = res[:, :, :5]
resid_stats = torch.cat((res.mean(dim=(3, 4)).flatten(1), res.std(dim=(3, 4)).flatten(1)), 1)   # 每通道每时间位置的均值与空间标准差
probe(vid, "frozen X-CLIP clip vector only")
probe(trj, "trajectory statistics only (16-d)")
probe(resid_stats, "residual channel statistics only (7 channels x 8 positions, mean+sd)")
probe(torch.cat((resid_stats[:, :40], resid_stats[:, 56:96]), 1), "pixel residual statistics only (5 channels)")
probe(torch.cat((vid, trj), 1), "X-CLIP vector + trajectory statistics")
probe(torch.cat((vid, trj, resid_stats), 1), "X-CLIP vector + trajectory + residual statistics")

sys.path.insert(0, str(ROOT / "runs/r016_training_20261201/code"))
from model import Detector
ev_ids = ev_t.nonzero().flatten(); perm = ev_ids[torch.randperm(len(ev_ids), generator=torch.Generator().manual_seed(20261202))]
B["permutation_ablation"] = {}
for seed in (17, 43):
    for arm in ("i0d0", "i1d1", "ann_reference"):
        net = Detector(integrate=arm.startswith("i1"), discrete=arm.endswith("d1"), video_dim=vid.shape[-1], dense_reference=arm == "ann_reference")
        net.load_state_dict(torch.load(RUN / f"seed{seed}/{arm}.pt", weights_only=True, map_location="cpu")); net.to(dev).eval()
        row = {}
        for name, which in (("intact", ()), ("temporal input shuffled across clips", ("r",)), ("X-CLIP vector shuffled", ("v",)),
                            ("trajectory statistics shuffled", ("t",)), ("temporal input + trajectory shuffled", ("r", "t"))):
            sc = np.full(len(label), np.nan)
            with torch.inference_mode():
                for a, b in zip(ev_ids.split(64), perm.split(64)):
                    o = net(res[b if "r" in which else a].to(dev), vid[b if "v" in which else a].to(dev), trj[b if "t" in which else a].to(dev))
                    sc[a.numpy()] = o["logit"].float().cpu().numpy()
            row[name] = round(macro(sc), 4)
        with torch.inference_mode():
            sc = np.full(len(label), np.nan)
            for a in ev_ids.split(64):
                sc[a.numpy()] = net(res[a].to(dev), vid[a].to(dev), trj[a].to(dev))["auxiliary"].float().cpu().numpy()
            row["auxiliary head (temporal branch alone)"] = round(macro(sc), 4)
        B["permutation_ablation"][f"seed{seed}/{arm}"] = row
        log("ablation", seed, arm, row)
        del net; torch.cuda.empty_cache()
(OUT / "n3_check_B.json").write_text(json.dumps(B, indent=1))
log("DONE", round(time.time() - t0), "s")
