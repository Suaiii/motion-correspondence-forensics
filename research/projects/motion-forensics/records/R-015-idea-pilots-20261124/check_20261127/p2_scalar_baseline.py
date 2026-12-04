"""11/27 核对：P2 中 V 与 P 的可分性，是否能被一个与"生成"无关的画质标量解释。

对 24 来源 × 3 强度的 matched V 与 P（FFV1 母版），用 ffmpeg 计算三个标量：
  sobel   逐帧 Sobel 梯度均值的片段平均（锐度）
  diff    相邻帧绝对差均值的片段平均（时间变化量）
  psnr    P 相对 V 的平均 PSNR（内容改变量，只描述，不参与分类）
同时汇总 P2 读出的训练损失。只读，CPU，输出写到本脚本所在目录。
"""
import json, subprocess, re, statistics as st
from pathlib import Path

R = Path('/root/autodl-tmp/cvpr27/runs/prelim_p2_native_20261125'); OUT = Path(__file__).resolve().parent


def yavg(path, vf):
    p = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '4', '-i', str(path), '-vf',
                        vf + ',signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-', '-f', 'null', '-'],
                       capture_output=True, text=True, check=True)
    v = [float(x) for x in re.findall(r'YAVG=([0-9.]+)', p.stdout)]
    assert v, path
    return st.mean(v)


def psnr(a, b):
    p = subprocess.run(['ffmpeg', '-nostdin', '-v', 'info', '-threads', '4', '-i', str(a), '-i', str(b), '-lavfi', 'psnr', '-f', 'null', '-'],
                       capture_output=True, text=True, check=True)
    return float(re.findall(r'average:([0-9.inf]+)', p.stderr)[-1])


rows = []
for d in sorted(x for x in R.iterdir() if x.is_dir() and x.name.startswith('G1-')):
    for s in ('0.3', '0.5', '0.7'):
        v, p = d / s / 'V_matched.mkv', d / s / 'P.mkv'
        assert v.exists() and p.exists(), (d, s)
        row = dict(anchor=d.name, strength=s, psnr_P_vs_V=psnr(p, v))
        for arm, f in (('V', v), ('P', p)):
            row['sobel_' + arm] = yavg(f, 'format=gray,sobel')
            row['diff_' + arm] = yavg(f, 'format=gray,tblend=all_mode=difference')
        rows.append(row); print(row, flush=True)
(OUT / 'p2_scalar_rows.json').write_text(json.dumps(rows, indent=1))


def auc(neg, pos):
    return sum((b > a) + .5 * (b == a) for b in pos for a in neg) / (len(neg) * len(pos))


summary = {}
for s in ('0.3', '0.5', '0.7'):
    r = [x for x in rows if x['strength'] == s]
    assert len(r) == 24
    summary[s] = dict(
        psnr_P_vs_V_median=st.median(x['psnr_P_vs_V'] for x in r),
        sobel_auroc_P_higher=auc([x['sobel_V'] for x in r], [x['sobel_P'] for x in r]),
        sobel_P_lower_count=sum(x['sobel_P'] < x['sobel_V'] for x in r),
        sobel_ratio_median=st.median(x['sobel_P'] / x['sobel_V'] for x in r),
        diff_auroc_P_higher=auc([x['diff_V'] for x in r], [x['diff_P'] for x in r]),
        diff_P_lower_count=sum(x['diff_P'] < x['diff_V'] for x in r),
        diff_ratio_median=st.median(x['diff_P'] / x['diff_V'] for x in r))

loss = {}
for f in sorted((R / 'readouts').rglob('*_seed*.json')):
    j = json.loads(f.read_text())
    strength = next((part for part in f.parts if part in ('0.3', '0.5', '0.7')), '?')
    loss.setdefault((strength, j['kind']), []).append(j['training_loss'])
summary['training_loss_mean'] = {f'{k[0]}|{k[1]}': [round(st.mean(v), 4), round(min(v), 4), round(max(v), 4), len(v)] for k, v in sorted(loss.items())}
(OUT / 'p2_scalar_summary.json').write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
