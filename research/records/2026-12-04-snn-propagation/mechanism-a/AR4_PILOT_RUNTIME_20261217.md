# A-R4 种子 101 首次执行退出 · 2026-12-17

队列 `a394212dac31819bef299222d89427237e01d171` 启动种子 101 / H / i1d1。`gpu-exec` 成功取得共享锁并立即释放；锁等待 0.09 秒。提取器在配置方向字段检查时因引用不存在的 `training_direction` 退出 1。错误发生在检查点加载、缓存行读取和模型前向之前。

云端日志 `runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1/logs/101-H-i1d1-D.log` SHA-256：
`c0094c4f2087e343f49da6811d6c37958c6b9b710214bf511fc7bf4cd6ef7a7f`。
失败回执 `queue-failure-20261217T141116Z.json` SHA-256：
`ab7f458cb3bedf7c1f768c967016a5436529e2e2ce3e1adf451ef2d3314ab6ad`。

`queue-state.json` 标记 `failed_attempt_resumable_after_review`，已核对共享 GPU 锁已释放；未创建首个 cell、预测或门图产物。根因是提取器仍使用过期配置键；它现改为检查本线固定来源值 `H`/`W`。在修复版提交并推送前不续跑；后续必须从种子 101 / H / i1d1 原位恢复。
