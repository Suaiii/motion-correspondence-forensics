# B8 固定输入回放设备差异复盘 · 2026-12-19

**结论：相同 RGB 的 CPU/CUDA residual 差异可复现；B7 原判据仍失败。** attempt-06 的固定输入回放按 N3 六行和 B4 九行完成了核定批序/设备路径重建。B4 九条 `prepared.json.original_rgb_sha256` 全部匹配；N3 原 RGB 文件哈希不可得，但源媒体 SHA、身份、有理 PTS、重复位置和生产 batch 约束已核对。

## 误差证据

- N3 CPU residual 对缓存最大差 `2.86102294921875e-6`；六行逐样本最大差依次为 `9.5367431640625e-7`、`1.430511474609375e-6`、`2.86102294921875e-6`、`9.5367431640625e-7`、`1.430511474609375e-6`、`7.152557373046875e-7`。
- B4 CPU residual 对缓存最大差 `7.62939453125e-6`；九行最大差为 `1.9073486328125e-6`、`3.814697265625e-6`、`7.62939453125e-6`、`1.9073486328125e-6`、`3.814697265625e-6`、`1.43051171875e-6`、`1.9073486328125e-6`、`1.9073486328125e-6`、`2.86102294921875e-6`。
- 相同 RGB 交叉比较 CPU residual 与 CUDA residual 时，误差逐行逐项复现上述差异；CUDA 派生的五路像素、两路局部轨迹、video 和 trajectory 汇总与缓存最大差均为 `0`，最小余弦为 `0.9999999999999998`。
- CUDA 生产路径五路像素逐通道均逐位相等：N3 为 `6/6`，B4 为 `9/9`；laplace、edge、chroma、frame_difference、second_difference 五路最大误差均为 `0`。

`features.py` 的 `pixel_residual` 使用 `float32` RGB、卷积、平方开根、差分归一化和 adaptive average pooling。相同 RGB 在 CPU 直接执行该函数时产生 residual 差异，而同 RGB 进入 CUDA 路径时逐位回到缓存值；这验证当前 CPU/CUDA 算子路径不等价，支持设备/算子差异解释。历史生产环境的完整版本封签未找到：N3 的 `run.py` 默认在 CUDA 可用时使用 CUDA、线程数 2，回放合同为 cache batch=4，但 N3 缓存构建命令/环境日志未保留；B4 cache builder 默认 `--device cuda`，历史 PyTorch/CUDA/cuDNN 版本未随缓存保存。因此该差异解释有直接同输入证据，但历史生产环境版本尚未完全还原。B7 的 CPU `≤1e-6` 判据仍记录失败。

## 建议

未来协议应把“原生产设备同路径回放”作为输入语义门，并把 CPU 重算误差作为单独诊断项；若仍保留 CPU 判据，应预先冻结 CPU 与 CUDA 的分开阈值和算子后端。不能追改 B7，也不能用本证据放行 N3 `scaled` 初始化。最值得做的下一项仍是追溯缓存生产者完整运行环境；若历史封签无法恢复，应把该项明确标为未还原。

机器原始报告保留在云端 `runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/attempt-06/input-replay.json`；B8 全库结果见 [full-screen-03 复盘](REVIEW_B8_FULL_SCREEN_20261219.md)。
