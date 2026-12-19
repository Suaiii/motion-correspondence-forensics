# 结果更正 · 2026-12-19

`full-screen-03` 已按本预注册运行并退出码 0；独立 receipt verifier 逐路由、逐候选、旧对计数和阴性抽样复核也退出码 0。结果见 [full-screen-03 复盘](REVIEW_B8_FULL_SCREEN_20261219.md) 与 [紧凑回执](B8_FULL_SCREEN_RECEIPT_20261219.json)。本预注册的工程门已完成，但 347 个新候选和 400 个阴性审阅表尚未填写人工判定，且 B7 CPU 输入 residual 门仍失败，因此不放行初始化。

# B8 全库筛查数值一致性修订 · full-screen-03 · 2026-12-18

**状态：冻结，待提交后运行。** full-screen-02 的主路由与独立复算均生成 978,000 个 top-50 pair，但 set 不同，故不能因计数一致放行。差异来自 primary `float32` 与 verifier `float64` 范数/余弦排序：top-50 边界近似同分项顺序可能不同。独立 verifier 已改为独立组织的 `float32` 归一化，按相同行号规则复算；新增测试逐元素比较 normalized embeddings 与每 query 全排序结果。筛查算法、库、阈值和候选定义保持不变。

full-screen-02 的运行材料留在 `.../full-screen-02/`，只作失败审计；不复用其 signature 或路由产物。full-screen-03 必须独立完整重建。

## 冻结要求

- 运行号 `b8_screen_replay_v1/full-screen-03`，仅新目录，输出写 `results/`。固定 attempt-06 pilot receipt SHA `81d98d27ba0fb9c2bd40d96fee6f5de27176c907d94e4ed5ac9c1eb377ddb88d` 且 `pilot_pass=true`。
- 查询/目标分母、top-50 排序、lineage/SHA/首窗、多时刻复算、旧 pair 处理、阴性选择、盲审和资源线完整沿用 `B8_FULL_SCREEN_PREREG_02_20261218.md`；唯一数值实现修订是 verifier 同主合同采用 `float32` cosine 排序。
- 开跑前核验新配置中 commit、prereg、所有源码 SHA、pilot 回执、冻结资产、目录全新与资源停止线。CPU-only，不跑 GPU、不算检测分、不训练/更新权重。
- 必须要求路由 pair sets 完全相等，不能降低成仅比较计数；若再失败，保留目录并停止，不调阈值、不重用任何前次路由/签名。
