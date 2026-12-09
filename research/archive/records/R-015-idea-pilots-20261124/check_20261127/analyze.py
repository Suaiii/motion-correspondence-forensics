"""11/27 核对的汇总计算。只读本目录与 ../p3_p7 下的紧凑产物，纯标准库。
用法：python3 -I analyze.py   （在本目录运行，写出 CHECK_SUMMARY.json）
"""
import json, collections, random, statistics as st
from pathlib import Path

H = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)


def auc(neg, pos):
    return sum((b > a) + .5 * (b == a) for b in pos for a in neg) / (len(neg) * len(pos))


def boot_mean(d, n=2000):
    b = sorted(st.mean(random.choices(d, k=len(d))) for _ in range(n))
    return [round(b[int(.025 * n)], 3), round(b[int(.975 * n) - 1], 3)]


random.seed(20261127)
out = {}

pred = [json.loads(l) for l in (H / '../p3_p7/predictions.jsonl').open()]
assert len(pred) == 5400
P = collections.defaultdict(dict)
for r in pred:
    P[(r['generator'], r['condition'], r['seed'])][r.get('anchor_id') or r['source_video_id']] = r['scores']
vals = lambda g, c, s, k='score': [v[k] for v in P[(g, c, s)].values()]

# 1. 报告数值复算：同条件对称 AUROC
out['p3_symmetric_auroc_full_score'] = {
    f'{g}|{c}': [round(auc(vals('real', c, s), vals(g, c, s)), 4) for s in SEEDS]
    for g in ('HunyuanVideo', 'Wan2.1_same_vae')
    for c in ('original', 'x264_crf28_default', 'x264_crf38_default', 'x265_crf28_default', 'scale0.5')}

# 2. 两臂的分辨率是否完全分离
o0 = [r for r in pred if r['condition'] == 'original' and r['seed'] == 0]
res = lambda g: sorted({(r['stream']['width'], r['stream']['height']) for r in o0 if r['generator'] == g})
out['resolution_by_arm'] = {g: res(g) for g in ('real', 'HunyuanVideo', 'Wan2.1_same_vae', 'paired_O')}

# 3. 真实来源偏移：Vript 真实片（原始文件，官方读法）对 AIGVDBench 真实片
raw = [json.loads(l) for l in (H / 'raw_vript_scores.jsonl').open()]
assert len(raw) == 144
RW = collections.defaultdict(dict)
for r in raw:
    RW[(r['read'], r['seed'])][r['anchor_id']] = r['scores']
src = {}
for k in ('score', 'z_artifact', 'z_semantic'):
    rows = []
    for s in SEEDS:
        a = vals('real', 'original', s, k); v = [x[k] for x in RW[('raw_first31', s)].values()]
        hun = vals('HunyuanVideo', 'original', s, k); wan = vals('Wan2.1_same_vae', 'original', s, k)
        thr = sorted(a)[-2]
        rows.append(dict(seed=s, median_aigvd_real=round(st.median(a), 2), median_vript_real=round(st.median(v), 2),
                         median_hunyuan=round(st.median(hun), 2),
                         auroc_vript_real_over_aigvd_real=round(auc(a, v), 3),
                         vript_real_flagged_at_1of24_threshold=sum(x > thr for x in v),
                         hunyuan_flagged_at_same_threshold=sum(x > thr for x in hun),
                         auroc_hunyuan_vs_aigvd_real=round(auc(a, hun), 3), auroc_hunyuan_vs_vript_real=round(auc(v, hun), 3),
                         auroc_wan_vs_aigvd_real=round(auc(a, wan), 3), auroc_wan_vs_vript_real=round(auc(v, wan), 3)))
    src[k] = rows
out['real_source_shift'] = src
out['master_pipeline_changes_score_max_abs'] = max(
    abs(P[('paired_O', 'original', s)][a]['score'] - RW[('raw_window49', s)][a]['score']) for s in SEEDS for a in RW[('raw_window49', s)])

# 4. 处理后的真实片：固定阈值误报数，以及"处理过的真实 对 未处理的生成"
drift = {}
for c in ('original', 'x264_crf23_default', 'x264_crf28_default', 'x264_crf33_default', 'x264_crf38_default', 'x265_crf28_default',
          'fps30_dupdrop', 'scale0.75', 'scale0.5'):
    fp, xa = [], []
    for s in SEEDS:
        thr = sorted(vals('real', 'original', s))[-2]
        fp.append(sum(x > thr for x in vals('real', c, s)))
        xa.append(round(auc(vals('real', c, s), vals('HunyuanVideo', 'original', s)), 3))
    drift[c] = dict(real_mean_score=round(st.mean(st.mean(vals('real', c, s)) for s in SEEDS), 2),
                    real_flagged_of_24=fp, auroc_processed_real_vs_unprocessed_hunyuan=xa)
out['processed_real'] = drift

# 5. 同源配对：VAE 往返、部分去噪各自让同一片段的分数变多少
p2 = [json.loads(l) for l in (H / 'p2_cadet_scores.jsonl').open()]
assert len(p2) == 432
Q = collections.defaultdict(dict)
for r in p2:
    Q[(r['strength'], r['arm'], r['seed'])][r['anchor']] = r['scores']
pair = {}
for k in ('artifact_logit', 'generic_logit', 'z_semantic', 'score'):
    d = {}
    rows = []
    for s in SEEDS:
        O = P[('paired_O', 'original', s)]; V = Q[('0.3', 'V', s)]
        x = [V[a][k] - O[a][k] for a in O]
        rows.append(dict(up=sum(v > 0 for v in x), mean=round(st.mean(x), 2), ci=boot_mean(x)))
    d['O_to_V'] = rows
    for t in ('0.3', '0.5', '0.7'):
        rows = []
        for s in SEEDS:
            V = Q[(t, 'V', s)]; R = Q[(t, 'P', s)]
            x = [R[a][k] - V[a][k] for a in V]
            rows.append(dict(up=sum(v > 0 for v in x), mean=round(st.mean(x), 2), ci=boot_mean(x),
                             unpaired_auroc=round(auc([V[a][k] for a in V], [R[a][k] for a in V]), 3)))
        d['V_to_P_' + t] = rows
    pair[k] = d
out['paired_cadet_change'] = pair

# 6. P 与 V 的画质差
sc = json.load((H / 'p2_scalar_rows.json').open())
out['p2_quality_gap'] = {t: dict(
    psnr_P_vs_V_median=round(st.median(x['psnr_P_vs_V'] for x in sc if x['strength'] == t), 2),
    sharpness_ratio_P_over_V_median=round(st.median(x['sobel_P'] / x['sobel_V'] for x in sc if x['strength'] == t), 3),
    P_less_sharp_count=sum(x['sobel_P'] < x['sobel_V'] for x in sc if x['strength'] == t)) for t in ('0.3', '0.5', '0.7')}

# 7. 在相位扫描残差上：均值读出 对 周期读出
pr = json.load((H / 'p1_readout_rows.json').open())
rd = {}
for k in ('E_mean', 'C4', 'Ppk', 'dE4'):
    o = [r['O'][k] for r in pr]; v = [r['V'][k] for r in pr]
    b = []
    for _ in range(2000):
        i = [random.randrange(24) for _ in range(24)]
        b.append(auc([o[j] for j in i], [v[j] for j in i]))
    b.sort()
    rd[k] = dict(auroc_V_higher=round(auc(o, v), 3), ci=[round(b[50], 3), round(b[1949], 3)], V_higher_count=sum(y > x for x, y in zip(o, v)),
                 median_O=o and float(f'{st.median(o):.4g}'), median_V=float(f'{st.median(v):.4g}'))
out['p1_readout_on_scan_residual'] = rd

(H / 'CHECK_SUMMARY.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
