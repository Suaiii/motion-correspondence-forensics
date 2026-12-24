# 12 月 12 日复核｜固定输入后的离散与连续对照

证据版本 `f8b0ad9`。本页只复算已完成的开发试验，不改变预注册门槛。[本轮结项](E2_FOLLOWUP_CLOSEOUT_20261212.md) · 下一轮 Goal 草案（历史 `40ca274:research/records/2026-12-04-snn-propagation/NEXT_GOAL_20261212.md`）

**更正：撤回“相位偏移后 SNN 少降约 0.55 个百分点”作为当前管线的读数。** 原试运行重提时，RGB 像素相同，但 X-CLIP 收到的张量内存布局不同。[单因素回放](E2_REPLAY_20261212.md)在 32 条上重现了两个版本；固定归档布局后，180 条 × 3 个种子 × 6 个系统的 3,240 个零相位分数全部与归档相同。旧日志保留，后续以[修复版回执](E2_PHASE_FIXED_RESULTS_20261212.json)为准。

## 相位偏移的净差

同一批 60 个开发祖先，每组真实、HunyuanVideo、Wan2.1 各一条。以下是 17、29、43 三个固定种子的平均，宏 AUROC 对两种生成器等权。比较同次提取的零相位与 +1/48 秒相位。仅为取帧敏感性，未经 CRF 38。

| 系统 | 零相位 | 偏移后 | 变化（百分点） |
|---|---:|---:|---:|
| 独立 SNN | 0.8294 | 0.7998 | −2.96 |
| 连续积分 | 0.8240 | 0.7957 | −2.83 |
| 统计 MLP | 0.7146 | 0.7011 | −1.35 |
| 语义 | 0.7761 | 0.7680 | −0.81 |
| 语义 + SNN | 0.8617 | 0.8476 | −1.41 |
| 语义 + 连续积分 | 0.8615 | 0.8425 | −1.90 |

**直接对比两个时序臂。** 每项先计算偏移后减零相位，再算 SNN 减连续，所有数字均为百分点。按祖先成组重采样，两个臂、相位、生成器和种子共享抽样；固定校准阈值与训练种子。

| 指标 | SNN 变化 | 连续变化 | 变化之差 [配对 95% 区间] |
|---|---:|---:|---:|
| 宏 AUROC | −2.96 | −2.83 | −0.13 [−2.06, +1.77] |
| 真实误报率（5% 目标） | +3.89 | +1.67 | +2.22 [−0.56, +5.56] |
| Hunyuan 召回（同阈值） | −3.89 | −1.67 | −2.22 [−8.33, +3.89] |
| Wan 召回（同阈值） | −7.78 | −7.22 | −0.56 [−7.22, +5.56] |

这些是事后配对分析。四个区间都跨零，既不能给两臂排出稳定优劣，也不能凭此宣布等效。原 60 组中只有 18 组的三方像素变化落在共同范围，要求至少 24 组。独立的另一批 60 组与原批次无重叠，[共同网格](E2_COMMON_GRID_20261212.md)下三方为 8/60，两组真实–生成配对为 19/60 与 21/60。等剂量三方 0/60 是干预生成未达标，不能解释成模型没有响应。

## 哪些问题已关闭

- **输入一致性**：软件路径差异已修复。最坏样本中的放电档位变化来自对布局数值差的响应，不能外推到社媒传播，也不能仅凭极值选方法。
- **训练入口**：[常规训练](TRAIN_ENTRY_20261212.md)可显式启用 `--atan-backward triton`，8 步权重及分数文件哈希一致；短测 36.81 → 47.79 视频/秒。[独立热态短测](TRAIN_SPEED_20261212.md)为 66.16 → 138.83 视频/秒，二者计时范围不同。[预处理复用](E2_PREPROCESS_20261212.md)仅验证了重复处理加速，冷写不省时。
- **输入材料**：[原生审计](E2_SUPPORT_AUDIT_20261212.md)的 1,000 个开发组中没有同时匹配原生时基和几何的三元组。不能靠同一批次扩样解决。先查匹配材料，同时另做不经过二次编码的数值诊断。原 E2、P0.7 和传播门槛保持。

## 复算说明

只读云端 `runs/r016_e2_phase_fixed_20261212_v1/pilot/{scores.npz,timing.jsonl,summary.json}`，已与修复回执的两个文件 SHA 核对。逐组核对三角色排列、无重复索引及与旧表的索引和归档分数一致性。共同网格、布局和原生盘点三份云端摘要与 Git 中 JSON 内容相同。以下为在云端项目根可复算直接对比的只读代码：

```python
from pathlib import Path
import json
import numpy as np

p = Path('runs/r016_e2_phase_fixed_20261212_v1/pilot')
z = np.load(p / 'scores.npz', allow_pickle=False)
rows = [json.loads(x) for x in (p / 'timing.jsonl').read_text().splitlines()]
j = json.loads((p / 'summary.json').read_text())
assert len(rows) == len(set(z['indices'])) == 180
for i in range(0, 180, 3):
    group = rows[i:i+3]
    assert [r['role'] for r in group] == ['real','HunyuanVideo','Wan2.1']
    assert len({r['ancestor_id'] for r in group}) == 1
names, ix = np.unique([r['ancestor_id'] for r in rows[::3]], return_inverse=True)
assert len(names) == 60
w = np.random.default_rng(40617).multinomial(60, np.full(60, 1/60), size=2000)[:, ix]
w = np.vstack([np.ones(60), w])

def delta(arm):
    changes = []
    for seed in ('17', '29', '43'):
        x = z[seed + '_' + arm].reshape(60, 3, 3)
        assert np.array_equal(x[:,:,0], x[:,:,1])
        entry = j['all_complete']['heads'][seed][arm]
        cut = entry['thresholds']['0.05']['frozen_threshold']
        out = []
        for c in (1, 2):
            diff = x[:,1:,c,None] - x[None,None,:,0,c]
            kernel = ((diff > 0) + .5*(diff == 0)).mean(1)
            auc = ((w @ kernel) * w).sum(1) / 3600
            assert abs(auc[0] - entry['auc']['macro'][c]['point']) < 1e-10
            out.append(np.column_stack([auc, w @ (x[:,:,c] > cut).astype(float) / 60]))
        changes.append(out[1] - out[0])
    return 100 * np.mean(changes, axis=0)

d = delta('i1d1') - delta('i1d0')
print(d[0], np.quantile(d[1:], [.025, .975], axis=0))
```
