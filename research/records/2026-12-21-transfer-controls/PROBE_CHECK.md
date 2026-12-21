# A · 冻结模型探针工程回放

基点 `63a76690`。合成测试 **7/7 通过**，含离散与连续两臂的完整 B4 形状。测试使用随机初始化和手工设定的合成配置，未加载训练权重、真实视频、缓存或评估行。当前结果只验收工程路径。逐层科学试验、已归档端点的分数复现及来源归因仍待单独放行。

[冻结方案](../2026-12-20-transfer/PROBE_A.md) · [工具实现](../../../research-code/snn_mast_baseline/transfer_probe.py) · [合成测试](../../../research-code/snn_mast_baseline/test_transfer_probe.py)

## 实测

| 检查 | 合成实测 |
|---|---|
| 无干预恒等回放 | 两臂各以 `2×8×7×14×14` 输入、八块、宽度 256、块尺度 2 回放。钩子和原生产路径的 Z、O logit 均逐位相等，最大绝对差 0。LIF 输出与原实现、模型参数及缓冲区与回放前快照也逐位相等。注入 Z 偏差会触发异常并清除钩子。 |
| Q/C/U 与复位 | 同一预激活覆盖负区、半整数阈值、上端饱和和超出上界。仅换输出保持膜电位与复位后状态逐位相同。手算样例的第二步归一化膜电位由 `0.46875` 变为 `0.515625`，原 Q 输出由 `0` 变为 `0.25`。仅换末步复位时，复位后状态最大差 `0.123507`、O 最大差 `0`。 |
| 块内单点 | 合成第 1 块 Q/K/V 共用相同的三份预激活张量，分别用 Q 或 C。输入 LIF 与融合输出逐位相等，第 1 块输出最大差 `0.976152`。注意力输出和 MLP 两处也分别确认了取样位置。 |
| 卷积与 GroupNorm | 软阈值输出、卷积输出、GN 输出分开采集。完整形状两臂的 Conv/GN 分别与独立函数式计算逐位相等。合成组内常量平移的最大差在 GN 前为 `6`、GN 后为 `2.38419e-7`。保序统计随合成输入的帧次序一起重排。 |
| 门图与秩 | 合成门图的 `Z ≈ g @ A.T + b` 最大绝对差 `2.21762e-7`。`A` 为 `256×24`，相对奇异值门槛 `1e-5` 下 `rank(A)=24`，样本中心化 `rank(Z)=24`，未中心化为 `25`。去掉直接投影后合成 `rank(A)=8`。空间排列不同但逐帧统计相同的门图得到逐位相同的 Z。 |

从仓库根目录运行。实测 Python `3.10.20`、PyTorch `1.13.1+cpu`，测试耗时 `3.183 s`，退出码 `0`。

```powershell
& 'E:/anaconda/envs/osn_video2/python.exe' -B 'research-code/snn_mast_baseline/test_transfer_probe.py'
```

## 可调用接口

将 `research-code/snn_mast_baseline` 放在模块搜索路径，传入已处于 `eval()` 的有限 FP32 张量和 B4 风格 `Detector`。接口只收内存对象，不读磁盘，也不改动模型权重。用小批量采集完整张量，同一模型实例串行调用。

```python
from transfer_probe import BlockProbe, gate_readout_map, numerical_rank, qcu, replay, spatial_moments

base = replay(model, x)                         # [B,8,7,H,W]，内部验收 Z/O 恒等
same_tensor = qcu(base.lif.preactivation)       # Q−C 测取整，C−U 测截断
alternate = "C" if model.discrete else "Q"
emit = replay(model, x, output=alternate)      # 仅换送融合的输出
feedback = replay(model, x, reset=alternate)    # 仅换用于复位的算子
joint = replay(model, x, output=alternate, reset=alternate)
last = replay(model, x, reset=alternate, steps=(7,))
local = replay(model, x, block_probe=BlockProbe(1, "qkv", alternate))

conv_moments = spatial_moments(base.stages["conv"])  # [B,T,C,4]，保持帧顺序
gn_moments = spatial_moments(base.stages["gn"])
A, b = gate_readout_map(model)
rank_A = numerical_rank(A)
rank_Z = numerical_rank(base.stages["z"], centered=True)
```

- `Replay` 返回 O `logit`、`stages`、`lif` 和可选的 `block_preactivations`。`stages` 中 `event` 为卷积前输入，`conv` 为卷积后和 GN 前，`gn` 为 GN 后。另有 `input`、`fusion`、块 1/4/末块、`gate_logit`、`gate`、`gate_statistics` 和 `z`。空间张量为 `[B,T,C,H,W]`，门统计为 `[B,8,3]`。块探针块号从 1 起，位置为 `qkv`、`attention`、`mlp_hidden`、`mlp_output`。省略 `activation` 时只取样。
- `lif_replay(projected, threshold, tau, natural=..., output=..., reset=..., steps=...)` 可在投影张量上独立调用。`threshold`、`tau` 为已经过模型约束的逐通道向量。完整模型的 LIF 保留 `[B,T,7,通道宽度,H,W]`，可用 `.flatten(2,3)` 与 Conv/GN 通道布局对齐。`preactivation` 是复位前膜电位除阈值，`reset_output` 是乘阈值前的复位系数，`post_reset` 是膜电位原单位。复位改动沿反事实状态传播，U 仅可作输出。
- 秩上限来自冻结的加权求和、EMA 和两条仿射投影，共用 24 个逐帧统计输入。样本中心化秩还受样本数、统计覆盖和数值门槛约束。若映射满列秩，线性恢复的对象限于 24 个统计量。合成碰撞验证的是空间汇聚消去了排列差异，实际真假判别是否依赖这类差异尚未验证。
