"""11/30 对 R-016 已有逐样本结果的再分析。只读，CPU，纯标准库。
在服务器上运行：/root/autodl-tmp/cvpr27/runs/prelim_p3_p7_20261125/venv/bin/python reanalysis_20261130.py
输入：runs/snn_h1_20261128/samples.jsonl（H1 事件统计）、runs/snn_h3_20261128/responses.jsonl（H3 探针的三档 MSE）。
三个问题：
  A. H1 的 O/V 漂移不对称，有多少来自“第一次编码”（V 母版是无损的，O 此前已被压缩）。
  B. 探针响应曲线的形状，是否比 R-016 用的水平量更能跨内容区分压缩档位；类别泄漏多大。
  C. 缩放、帧率转换之后（最后一步仍是 CRF 23 编码），形状读数是否仍像 CRF 23。
统计量 B 是看过数据后在四个候选里比较的，属探索性结果。
"""
import json, math, random, statistics as st, collections

R = "/root/autodl-tmp/cvpr27/runs/"
random.seed(20261130)
C = ["original", "x264_crf23_default", "x264_crf28_default", "x264_crf33_default", "x264_crf38_default"]
S = lambda c: c.replace("x264_", "").replace("_default", "")


def boot(d, n=2000):
    b = sorted(st.mean(random.choices(d, k=len(d))) for _ in range(n))
    return b[int(.025 * n)], b[int(.975 * n) - 1]


def auc(neg, pos):
    return sum((b > a) + .5 * (b == a) for b in pos for a in neg) / (len(neg) * len(pos))


H = collections.defaultdict(dict)
for l in open(R + "snn_h1_20261128/samples.jsonl"):
    r = json.loads(l); H[(r["generator"], r["condition"])][r["video_id"]] = r["stats"]
P = collections.defaultdict(dict)
for l in open(R + "snn_h3_20261128/responses.jsonl"):
    r = json.loads(l); P[(r["generator"], r["condition"])][r["video_id"]] = r["mse"]
A = sorted(H[("paired_O", "original")])

print("== A. HF 事件均值：各臂均值；以及 V 减 O 的相对漂移差，按参照条件")
for g in ("paired_O", "paired_V"):
    print(" ", g, " ".join("%s %.3f" % (S(c), st.mean(v["event"][0]["mean"] for v in H[(g, c)].values())) for c in C))
rel = lambda g, a, ref, c, key, ch: H[(g, c)][a][key][ch]["mean"] / H[(g, ref)][a][key][ch]["mean"] - 1
for key in ("event", "raw"):
    for ch, name in ((0, "HF"), (2, "Chroma"), (3, "AbsDiff")):
        for ref, c in (("original", C[4]), ("original", C[1]), (C[1], C[4]), (C[2], C[4])):
            d = [rel("paired_V", a, ref, c, key, ch) - rel("paired_O", a, ref, c, key, ch) for a in A]
            print("  %-5s %-7s %s -> %s : V-O %+.4f [%+.4f,%+.4f]" % ((key, name, S(ref), S(c), st.mean(d)) + boot(d)))

print("== B. 探针统计量：水平量与形状量")
stats = {"level (R-016 所用)": lambda m: st.mean(math.log1p(x) for x in m),
         "low    ln mse@18": lambda m: math.log(m[0] + 1e-6),
         "shape  ln mse@18 - ln mse@38": lambda m: math.log(m[0] + 1e-6) - math.log(m[2] + 1e-6),
         "shape2 ln mse@18 - ln mse@28": lambda m: math.log(m[0] + 1e-6) - math.log(m[1] + 1e-6)}
for name, f in stats.items():
    print("####", name)
    for g in ("paired_O", "paired_V", "real", "HunyuanVideo", "Wan2.1_same_vae"):
        print("  %-16s" % g, " | ".join("%s %+.3f (sd %.3f)" % (S(c), st.mean(f(m) for m in P[(g, c)].values()),
                                                               st.pstdev([f(m) for m in P[(g, c)].values()])) for c in C))
    print("  同档位 V-O 偏移：", " ".join("%+.3f" % st.mean(f(P[("paired_V", c)][a]) - f(P[("paired_O", c)][a]) for a in A) for c in C))
    for g in ("paired_O", "real", "HunyuanVideo"):
        ids = sorted(P[(g, C[0])]); h, t = ids[:12], ids[12:]   # 两半来源不相交
        row = []
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (1, 4), (0, 4)):
            a = auc([f(P[(g, C[hi])][x]) for x in t], [f(P[(g, C[lo])][x]) for x in h])
            row.append("%s/%s %.2f" % (S(C[lo]), S(C[hi]), max(a, 1 - a)))
        print("  跨来源 AUROC %-13s" % g, "  ".join(row))
    a = auc([f(m) for m in P[("paired_O", C[2])].values()], [f(m) for m in P[("paired_V", C[2])].values()])
    print("  同为 CRF 28 时 V 对 O 的 AUROC（类别泄漏） %.3f" % max(a, 1 - a))

print("== C. 最后一步为 CRF 23 编码的条件，shape2 读数")
f = stats["shape2 ln mse@18 - ln mse@28"]
for g in ("paired_O", "real", "HunyuanVideo"):
    conds = ["x264_crf23_default", "scale0.5", "scale0.75", "scale1.25", "fps24_dupdrop", "fps30_dupdrop",
             "x264_crf28_default", "x265_crf28_default"]
    print("  %-13s" % g, " | ".join("%s %.2f" % (S(c), st.mean(f(m) for m in P[(g, c)].values())) for c in conds))
    ids = sorted(P[(g, "original")]); h, t = ids[:12], ids[12:]
    a = [auc([f(P[(g, C[2])][x]) for x in t], [f(P[(g, c)][x]) for x in h]) for c in ("scale0.5", "scale0.75", "scale1.25", "fps30_dupdrop")]
    b = auc([f(P[(g, C[1])][x]) for x in t], [f(P[(g, "x265_crf28_default")][x]) for x in h])
    print("    对 CRF 28 的跨来源 AUROC：scale0.5 %.2f scale0.75 %.2f scale1.25 %.2f fps30 %.2f；x265 CRF28 对 x264 CRF23 %.2f"
          % tuple([max(x, 1 - x) for x in a] + [max(b, 1 - b)]))
