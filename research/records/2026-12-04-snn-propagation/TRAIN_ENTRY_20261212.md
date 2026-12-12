# 常规训练入口的 ATan 后端复验 · 2026-12-12

已采用，待执行。复用 [ATan 工程短测](TRAIN_SPEED_20261212.md)已通过的 FP32 内核及原前向；不再做完整 A/B 性能实验。`train_temporal.py` 和 `p08_followup.py` 的训练入口显式接受 `--atan-backward triton`，原版为 `--atan-backward torch`（默认）。只改变离散 ATan 反向路径；连续和矩形代理保持原样。常规 P0.8 `curves` 和 `localize` 在回执记录后端，拒绝同一输出目录混合不同后端。未安装 Triton 或没有 CUDA 时显式启用会在开跑前失败，原版不依赖 Triton。

[复验配置](TRAIN_ENTRY_CONFIG_20261212.json)：现有 P0.8 精确缓存及原划分，种子 17、i1d1、FP32，微批 8 × 累积 8、原优化器、原采样顺序，8 个更新。走常规轨迹与保存函数；仅启用小型首步观测，记录第一微批膜电位/门控前值、放电、logits，第一有效批裁剪前梯度及 BatchNorm 状态。复验要逐项哈希相同，最终权重、各视图预测、损失与开发结果应相同。分别记录端到端和训练段吞吐，8 更新冷启动测值不代替原热态 A/B 门槛。

在云端项目根使用 `/root/miniconda3/bin/python -u <快照>/research-code/snn_mast_baseline/p08_followup.py backend-smoke <快照>/research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_CONFIG_20261212.json runs/r016_train_entry_20261212_v1/<后端> <SHA> --atan-backward <torch或triton>`。两条路径占同一 GPU 锁，E2 回放释放后串行运行。旧训练产物不变。

## 已通过：实际常规轨迹短复验

[机器回执](TRAIN_ENTRY_RESULTS_20261212.json)，实际代码 `b07ec17519074f6a692026ec9832c305632d1a5b`，云端 `/root/autodl-tmp/cvpr27/runs/r016_train_entry_20261212_v1/` 的 `torch/`、`triton/`。两边 8 步成功。56 次门控前值和放电输出、第一微批 logits、116 个参数梯度张量、BatchNorm 均值/方差哈希全部相同；计数均为 8。第 8 步权重和校准、精确网格、旧采样、打乱评分最大绝对差均为 0；两次已记录损失与训练 AUROC 相同。已用保存产物重新计算权重与分数差，并逐个核对文件哈希。

| 冷短程，含首步诊断 | 原版 `torch` | `triton` |
|---|---:|---:|
| 训练耗时（秒） | 13.91 | 10.71 |
| 512 次样本访问的吞吐（视频/秒） | 36.81 | 47.79 |
| 预检写出至回执时间（秒，含冻结评估、落盘，不含启动缓存加载） | 48.78 | 45.96 |

复验与旧热态测量的计时边界不同。后续同合同 GPU 训练可以显式启用；原版仍为默认和可重现的回退选项。没有为复验启动长训。
