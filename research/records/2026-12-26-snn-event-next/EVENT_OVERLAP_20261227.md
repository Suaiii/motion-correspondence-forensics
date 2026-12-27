# 方向 B 与既有伪事件工作的重叠｜2026-12-27

**撤回把“预测误差＋正负放电”整体当成新方向的建议，也撤回据此终止伪事件探索的判断。** 43.18% 是当前七路、编码和读出共同达到的转码宏召回，不是输入的信息上限。停止重复搜索同一缓存的改写，保留 `D_trace_rare` 作对照；[下一批](../2026-12-27-snn-bottleneck/PLAN.md)回到池化前的像素检验运动对应，并单独改读出。以下为旧实验复核。

| 已做 | 预测或比较的对象 | 对此次建议的限制 |
|---|---|---|
| 12/20 [真片条件残差](../2026-12-20-transfer/PLAN.md) · [实现](../../../research-code/snn_mast_baseline/real_residual.py#L19) · [结果](../2026-12-20-transfer/result.json) | 在 399 条训练真片上，用整段门后表示 Z 预测门前时空均值 P，将误差能量加到原分数 | 真片学习与残差异常分已做。旧双源迁移召回变化 −0.25 个百分点，95% 区间 [−1.26,+0.68]。没有预测下个时刻 |
| 12/25–26 [历史写入](../2026-12-25-snn-event-coding/PLAN.md#L43) · [历史读出](../../../research-code/snn_mast_baseline/event_control/match_detector.py#L12) · [联合学习](../2026-12-26-snn-event-match/LEARN.md) | 同格历史加权均值 H，读当前活动与 H 的差及跨通道关系；也试过学习衰减 | 用过去作参考、再取偏差已经采用。当前头训练目标是真假分类 |
| [极性](../2026-12-26-snn-event-match/POLARITY.md) · [原表](../2026-12-26-snn-event-match/polarity1/summary.json) | 亮度与高频相邻差分，在池化前分正负发放 | 与计数头组合，CRF32 实际 5% 等误报宏召回 44.47% → 41.71%，未替换 |
| [预测通信](../2026-12-26-snn-event-match/PREDICT.md) · [延时共发放](../2026-12-26-snn-event-match/COINCIDENCE.md) · [P1](p1/PLAN.md) | 相对上次计数发送增减；计算像素与轨迹前后一步的乘积；放大局部空间分歧 | 差分传输、跨时间对应、像素与轨迹分歧都有先例。精确传输不改变判决 |

还没有找到同构实测的部分是：**在只看到相同过去像素的前提下，加入过去的局部运动信息，能否比仅用像素历史更好地预测下一步像素变化；这种差异能否帮助区分未见生成视频？** 即使预测更准，也须另证判别增量。固定格点特征位移并非物体运动；已有跨通道乘积能表达部分线性预测误差，不能只换公式就算新增证据。

## 现有缓存不能直接检验严格的下一步预测

[前端](../../../research-code/snn_mast_baseline/features.py#L113)一次输入八帧。云端 X-CLIP 视觉编码层先在八帧的消息向量间做注意力，再将消息并入各帧的局部特征。历史读出本身只引用前序格点，但格点值已经可能受后帧影响。**整窗分类允许看到全部八帧，原有分类结果不因此失效。**

在服务器 CPU 上用合成张量做一次反例检查，始终保留前四帧。前四帧的两路局部轨迹共有 `(3+2)×14×14=980` 个有效数值。以下按通道、时刻、位置逐值计数，不能解释成视频占比或分类误差。

| 改变后缀 | 前四帧五路像素最大差 | 两路轨迹最大差 | 轨迹绝对差 > 1e−5 | 17 档轨迹计数改变 |
|---|---:|---:|---:|---:|
| 相同输入复算 | 0 | 0 | 0 | 0 |
| 仅第 5 帧 | 0 | 0.003062 | 912 | 0 |
| 第 5–8 帧 | 0 | 0.013292 | 961 | 4 |

复算环境：`torch 2.8.0+cu128`、`transformers 4.57.6`，特征源码和权重 SHA-256 均与[冻结记录](../2026-12-26-snn-event-match/inference/trace_v1.json)相同。在 `research-code/snn_mast_baseline/` 运行下列代码，仅构造合成输入。无需原始视频、标签或训练。

```python
import numpy as np
import torch, features
from event_control.match_predict import spikes

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.manual_seed(127)
model = features.load_backbone('/root/autodl-tmp/cvpr27/cache/xclip-base-patch16-d6184e3', 'cpu')
a = torch.rand(1, 8, 3, 224, 224)
b = a.clone()
b[:, 4:] = torch.rand_like(b[:, 4:])
c = a.clone()
c[:, 4] = b[:, 4]
x = features.archive_compatible_rgb(torch.cat([a, a.clone(), b, c] * 2))
assert (x[:, :4] == x[0:1, :4]).all()
r = features.encode(model, x)['residual'].numpy()
d = spikes(r)
for j in (1, 3, 2):
    err = np.abs(r[0, :4] - r[j, :4])
    print(err[:, :5].max(), err[:, 5:].max(), (err[:, 5:] > 1e-5).sum(),
          (d[0, :4, 5:] != d[j, :4, 5:]).sum())
```
