# 常规训练入口的 ATan 后端复验 · 2026-12-12

已采用，待执行。复用 [ATan 工程短测](TRAIN_SPEED_20261212.md)已通过的 FP32 内核及原前向；不再做完整 A/B 性能实验。`train_temporal.py` 和 `p08_followup.py` 的训练入口显式接受 `--atan-backward triton`，原版为 `--atan-backward torch`（默认）。只改变离散 ATan 反向路径；连续和矩形代理保持原样。常规 P0.8 `curves` 和 `localize` 在回执记录后端，拒绝同一输出目录混合不同后端。未安装 Triton 或没有 CUDA 时显式启用会在开跑前失败，原版不依赖 Triton。

[复验配置](TRAIN_ENTRY_CONFIG_20261212.json)：现有 P0.8 精确缓存及原划分，种子 17、i1d1、FP32，微批 8 × 累积 8、原优化器、原采样顺序，8 个更新。走常规轨迹与保存函数；仅启用小型首步观测，记录第一微批膜电位/门控前值、放电、logits，第一有效批裁剪前梯度及 BatchNorm 状态。复验要逐项哈希相同，最终权重、各视图预测、损失与开发结果应相同。分别记录端到端和训练段吞吐，8 更新冷启动测值不代替原热态 A/B 门槛。

在云端项目根使用 `/root/miniconda3/bin/python -u <快照>/research-code/snn_mast_baseline/p08_followup.py backend-smoke <快照>/research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_CONFIG_20261212.json runs/r016_train_entry_20261212_v1/<后端> <SHA> --atan-backward <torch或triton>`。两条路径占同一 GPU 锁，E2 回放释放后串行运行。旧训练产物不变。
