# B8 CPU residual 敏感性诊断预注册 · 2026-12-19

**状态：待提交后运行；CPU-only。** 目标是区分已观察到的 residual 误差是否依赖当前 CPU 线程数、组批方式或 5D tensor memory format。此诊断只读取 B7-input-v1 固定的 6 条 N3 与 9 条 B4 训练行、原始 RGB 和冻结 residual 缓存；不改变 `features.py` 算子、不改 B7 的 `1e-6` 判据、不访问其他 split、检测分数、主干前向、GPU、训练或权重。

## 冻结步骤

- 按原 `B7-input-v1` 哈希规则重选相同 6+9 行；N3 每来源 3 条，B4 每角色 3 条。校验 N3 原始媒体 SHA 与 PTS，B4 qualification、原始媒体 SHA、精确 8 Hz RGB 哈希。
- 对每行以冻结 `features.pixel_residual` 计算 residual，与对应缓存前五路像素逐值比较。每种 CPU 执行方式复用同一 RGB tensor；开始/结束确认 RGB tensor SHA 不变。
- 执行矩阵固定为 `threads={1,2,4}` × `batch_size={1,4,6,15}` × `memory_format={contiguous,channels_last_3d}`，共 24 个配置。按固定行序组 batch；小于目标 batch 的尾批保持实际尺寸，不补样本。
- 报告每配置、每池（N3/B4）、逐样本最大绝对误差；保留 CPU 原门槛 `1e-6` 作为对照。统计配置之间误差是否完全相同、是否出现配置敏感性。不得以任何设置下较小误差替换原冻结 replay 结果或追改门槛。
- 新运行号 `b8_screen_replay_v1/attempt-07-cpu-diagnostic`；只写云端新目录 `/root/autodl-tmp/cvpr27/runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/attempt-07-cpu-diagnostic/`。不覆盖 attempt-01–06 或 full-screen-01–03。

## 停止与解释

- 开始及结束检查 B8 根累计 ≤1 GiB、云盘可用空间 ≥40 GiB；越线立即停止，不扩容。
- 输入完整性校验、固定分母或输出形状不符即失败停止，保留现场。诊断不得通过 CUDA，也不触碰 GPU 锁。
- 若 CPU 设置间完全一致，结论只限于“当前 CPU 实现对所测线程/批形状/内存格式稳定”；这不能证明历史生产设备/版本，也不能撤销 B7 失败。若存在差异，逐设置报告，不选有利配置改门槛。
- 当前 CUDA 同设备路径相对缓存逐位一致、CPU 同 RGB 与 CUDA 的差异逐行复现；历史 N3 缓存完整运行时封签未找到。此诊断只补充 CPU 数值敏感性证据。

实现：[b8_cpu_residual_diagnostic.py](../../../../research-code/snn_mast_baseline/optimization_b/b8_cpu_residual_diagnostic.py)。

运行目录另暂存 `audit_native_windows.py` 与 `cache_native_pairs.py` 两个只读 helper，逐 SHA 封签；N3 `features.py` 仍从冻结 N3 producer 路径加载。它们只用于选行输入身份/PTS 和 B4 RGB 重建，不改变或覆盖来源代码。
