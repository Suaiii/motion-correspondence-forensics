# B8 full-screen-02 top-50 复算差异 · 2026-12-18

**状态：退出码 1；保留运行现场，不复用或覆盖。** 本轮从冻结源重新生成了 N3 19,560 条及当前 4,597 条签名，主路由完整处理全部 19,560 个 query。独立 verifier 与主路由的 embedding top-50 数均为 978,000，但 pair set 不同，route equality assertion 按冻结停止规则退出；没有后续多时刻并集分析、阴性抽样、人工审阅图或最终回执。

首次故障的 `lineage_tokens` schema 缺陷已修复。本次 mismatch 发生在余弦排序的数值实现：主路由以 `float32` 执行向量归一化与点积；独立 verifier 当时以 `float64` 求范数并造成更高精度分数。虽然点估计都合理且总数相同，近似同分项的 top-50 边界可能不同，不能仅凭计数相同验收。full-screen-03 固定与预注册原检索实现一致的 `float32` 归一化和稳定行号 tie-break，并增加精确比较规范化及排序的回归测试。top-k 定义、阈值和候选规则不变。

失败运行目录 `runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/full-screen-02/` 保持只读。签名文件为新运行完整重建结果，但不能引用它们作为通过证据；full-screen-03 会再完整解码/重建和复算。停止时 B8 根约 `128.7 MB`、云盘空余约 `74.0 GB`，均未越停止线。CPU-only，无 GPU 请求、detector score、训练或权重更新。
