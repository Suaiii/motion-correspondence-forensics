"""11/27 核对两件事，均只用已有产物，不训练，不接触封存最终集。

A. 公开 CaDet 三权重给 P2 的 matched V 与 P 评分（24 来源 × 3 强度）。
   问题：部分去噪是否让同一片段在公开检测器上更像生成？读法与 P3 的 paired_O/V 一致（clip_frames 取 0,4,…,28）。
B. 在 P1 的相位扫描残差 E[24,13] 上比较两种读出：
   mean  重建误差的平均幅值（等价于时间均值池化）
   comb  周期性统计量（C4、Ppk，已由 P1 算好）
   问题：在确实携带节律的信号上，周期读出是否优于均值读出。
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
import sys, json, fcntl, gc
from pathlib import Path
import numpy as np, torch, timm

R = Path('/root/autodl-tmp/cvpr27'); O = R / 'runs/prelim_p3_p7_20261125'; OUT = Path(__file__).resolve().parent
P1 = R / 'runs/p1_wan_native_20261125'; P2 = R / 'runs/prelim_p2_native_20261125'

# ---- B: CPU only
rows = []
for d in sorted(x for x in P1.iterdir() if x.is_dir() and x.name.startswith('G1-')):
    row = dict(anchor=d.name)
    for arm in 'OV':
        z = np.load(d / f'{arm}_scan480.npz'); E = z['E']; assert E.shape == (24, 13) and np.isfinite(E).all()
        s = json.loads((d / f'{arm}_scan480.json').read_text()); s = s.get('stats', s)
        row[arm] = dict(E_mean=float(E.mean()), E_mean_ex0=float(E[:, 1:].mean()), E_j0=float(E[:, 0].mean()),
                        C4=float(s['C4']), Ppk=float(s['Ppk']), dE4=float(s['dE4']))
    rows.append(row)
assert len(rows) == 24
(OUT / 'p1_readout_rows.json').write_text(json.dumps(rows, indent=1))

# ---- A: GPU
sys.path.insert(0, str(O / 'vendor/vae-rhythm-main'))
import vae_rhythm.cadet.models as models
models.dinov3 = lambda pretrained=True: timm.create_model(
    models.TIMM_ID, pretrained=pretrained, num_classes=0,
    pretrained_cfg_overlay={'file': str(R / 'models/dinov3_vitl16/model.safetensors'), 'hf_hub_id': None})
from vae_rhythm.cadet.detector import CaDet
from vae_rhythm.cadet.frames import clip_frames, FRAME_IDX

inputs = []
for d in sorted(x for x in P2.iterdir() if x.is_dir() and x.name.startswith('G1-')):
    for s in ('0.3', '0.5', '0.7'):
        for arm, name in (('V', 'V_matched.mkv'), ('P', 'P.mkv')):
            f = d / s / name; assert f.exists(), f
            inputs.append((d.name, s, arm, clip_frames(str(f))[FRAME_IDX]))
    print('frames', d.name, flush=True)
assert len(inputs) == 144
lock = open(R / 'runs/prelim_gpu.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX)
with (OUT / 'p2_cadet_scores.jsonl').open('w') as f:
    for seed in range(3):
        model = CaDet(str(R / f'models/cadet/seed{seed}'))
        for anchor, s, arm, x in inputs:
            sc = model.score_frames(x); assert all(np.isfinite(v) for v in sc.values())
            f.write(json.dumps(dict(anchor=anchor, strength=s, arm=arm, seed=seed, scores=sc)) + '\n'); f.flush()
        del model; gc.collect(); torch.cuda.empty_cache(); print('seed done', seed, flush=True)
print('DONE')
