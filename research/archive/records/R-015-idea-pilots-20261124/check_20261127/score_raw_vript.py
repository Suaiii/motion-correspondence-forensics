"""11/27 核对：paired_O 的高分来自真实来源，还是来自我们的母版管线？

对 24 个锚点的原始 Vript mp4 直接用公开 CaDet 三权重评分，两种读法：
  raw_first31   官方读法，读原始文件的前 31 帧。
  raw_window49  读与 paired_O 相同的 49 个原生帧索引，但不经过裁剪、FFV1 母版。
只读原始开发数据与公开权重，不训练，不接触封存最终集。输出写到本脚本所在目录。
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
import sys, json, io, hashlib, fcntl, gc
from pathlib import Path
import numpy as np, torch, timm
from PIL import Image

R = Path('/root/autodl-tmp/cvpr27'); O = R / 'runs/prelim_p3_p7_20261125'; OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(O / 'vendor/vae-rhythm-main'))
import vae_rhythm.cadet.models as models
models.dinov3 = lambda pretrained=True: timm.create_model(
    models.TIMM_ID, pretrained=pretrained, num_classes=0,
    pretrained_cfg_overlay={'file': str(R / 'models/dinov3_vitl16/model.safetensors'), 'hf_hub_id': None})
from vae_rhythm.cadet.detector import CaDet
from vae_rhythm.cadet.frames import clip_frames, FRAME_IDX, _slots, JPEG_Q
from vae_rhythm.video import read_frames


def jpeg_roundtrip(images):
    out = []
    for im in images:
        b = io.BytesIO(); im.save(b, 'JPEG', quality=JPEG_Q); b.seek(0)
        out.append(np.asarray(Image.open(b).convert('RGB')))
    return np.stack(out)


pairs = [json.loads(s) for s in (R / 'runs/p1_wan_native_20261125/pairs.jsonl').read_text().splitlines()]
assert len(pairs) == 24
inputs = []
for p in pairs:
    src = p['source']
    assert hashlib.sha256(Path(src).read_bytes()).hexdigest() == p['source_sha256'], src
    first = clip_frames(src)[FRAME_IDX]
    idx = p['indices']; assert len(idx) == 49
    assert idx == list(range(idx[0], idx[0] + 49)), idx
    frames = read_frames(src, num=31, start=idx[0])
    assert len(frames) == 31, (src, len(frames))
    window = jpeg_roundtrip(_slots(frames))[FRAME_IDX]
    inputs.append((p['anchor_id'], p['source_group'], src, frames.shape[1:3], first, window))
    print('frames', p['anchor_id'], frames.shape, flush=True)

lock = open(R / 'runs/prelim_gpu.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX)
with (OUT / 'raw_vript_scores.jsonl').open('w') as f:
    for seed in range(3):
        model = CaDet(str(R / f'models/cadet/seed{seed}'))
        for anchor, group, src, hw, first, window in inputs:
            for name, x in (('raw_first31', first), ('raw_window49', window)):
                s = model.score_frames(x)
                assert all(np.isfinite(v) for v in s.values())
                f.write(json.dumps(dict(anchor_id=anchor, source_group=group, source=src, height=int(hw[0]), width=int(hw[1]),
                                        read=name, seed=seed, scores=s)) + '\n'); f.flush()
        del model; gc.collect(); torch.cuda.empty_cache()
        print('seed done', seed, flush=True)
print('DONE')
