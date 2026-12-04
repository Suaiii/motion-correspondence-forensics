"""12/02 只读核对：N3 各臂的八个块里，注意力输出和 MLP 输出有多少是非零的。
CPU 运行。对比随机初始化与训练后的权重。输入为 64 条评估片段的缓存特征。
用法（服务器项目根目录）：CUDA_VISIBLE_DEVICES= /root/miniconda3/bin/python block_activity.py
"""
import json, sys
from pathlib import Path
import torch

torch.set_num_threads(8)
ROOT = Path("/root/autodl-tmp/cvpr27"); RUN = ROOT / "runs/r016_training_20261201/n3"
sys.path.insert(0, str(ROOT / "runs/r016_training_20261201/code"))
import model as M

data = torch.load(RUN / "features.pt", weights_only=True, map_location="cpu")
ev = [i for i, r in enumerate(data["rows"]) if r["split"] == "development_test"]
ids = torch.tensor(ev[:: len(ev) // 64][:64])
x = [data[k][ids] for k in ("residual", "video", "trajectory")]
out = {}


def measure(net):
    rec = []
    orig = M.Block.forward

    def forward(self, tokens, activate):
        batch, frames, patches, width = tokens.shape
        stream = tokens.flatten(1, 2) if self.dense_reference else tokens
        q, k, v = (p.unflatten(-1, (self.heads, width // self.heads)).transpose(-2, -3) for p in self.qkv(stream).chunk(3, dim=-1))
        if self.dense_reference:
            att = torch.nn.functional.scaled_dot_product_attention(q, k, v); pre = att
        else:
            q, k, v = (activate(p) for p in (q, k, v))
            pre = q @ (k.transpose(-1, -2) @ v) / patches
            att = activate(pre)
        hidden = torch.nn.functional.gelu(self.fc1(stream)) if self.dense_reference else activate(self.fc1(stream))
        mlp_pre = self.fc2(hidden); mlp = mlp_pre if self.dense_reference else activate(mlp_pre)
        rec.append(dict(qkv_nonzero=float((q != 0).float().mean()), attention_pre_max=float(pre.max()), attention_pre_mean=float(pre.abs().mean()),
                        attention_nonzero=float((att != 0).float().mean()), attention_mean=float(att.abs().mean()),
                        hidden_nonzero=float((hidden != 0).float().mean()), mlp_pre_max=float(mlp_pre.max()),
                        mlp_nonzero=float((mlp != 0).float().mean()), mlp_mean=float(mlp.abs().mean())))
        return orig(self, tokens, activate)

    M.Block.forward = forward
    try:
        with torch.inference_mode():
            net.eval(); net(*x)
    finally:
        M.Block.forward = orig
    keys = rec[0].keys()
    return {k: [round(r[k], 4) for r in rec] for k in keys}


for arm in ("i0d0", "i0d1", "i1d0", "i1d1", "ann_reference"):
    kw = dict(integrate=arm.startswith("i1"), discrete=arm.endswith("d1"), video_dim=512, dense_reference=arm == "ann_reference")
    torch.manual_seed(17); net = M.Detector(**kw)
    out[f"{arm}/init"] = measure(net)
    net.load_state_dict(torch.load(RUN / f"seed17/{arm}.pt", weights_only=True, map_location="cpu"))
    out[f"{arm}/trained_seed17"] = measure(net)
    print(arm, "done", flush=True)
Path(__file__).with_name("block_activity.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:28s} qkv!=0 {v['qkv_nonzero'][0]:.3f} | att_pre max {max(v['attention_pre_max']):.4f} | att!=0 by layer {v['attention_nonzero']} | mlp!=0 by layer {v['mlp_nonzero']} | mlp_pre max {max(v['mlp_pre_max']):.3f}")
