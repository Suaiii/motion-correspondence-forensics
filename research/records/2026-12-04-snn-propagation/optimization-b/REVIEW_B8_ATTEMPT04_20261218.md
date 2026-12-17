# B8 attempt-04 失败现场 · 2026-12-18

## 候选复算

- 内容脚本在 `attempt-04` 构造 24 个控制视图、处理 96 个当前干扰项，并用核准 X-CLIP 生成 48 个控制向量后运行候选生成器。它写出候选路由和候选并集。
- 独立路由复算未通过：复算器在 top-50 和首窗余弦计算前未对 synthetic target embedding 做 L2 归一化，而候选生成器已经归一化。逐路比较显示 direct lineage、media SHA、first-window hash 完全一致；top-50 与首窗 cosine 有差异（first-window cosine candidate 数 11 vs 1,152）。故 attempt-04 候选集合**不得**作为筛查结果，也不写真值映射。
- 现场包含盲态候选输入、候选输出、签名、临时媒体和向量批次，均保留在云端。

## 输入回放

- 公共 `gpu-exec` 运行使用 B8 锁定 SHA。N3 生产批次回放在首个 batch 的 CUDA 前向后 join 结果失败：cache `row` 对象没有 `cache_index` 字段；全局缓存行号应由 batch loop index 维护。
- 锁随失败进程退出由 OS 释放。没有写 `input-replay.json`；无训练、权重更新或 detector scores。

## 修复与下一步

attempt-05 继续使用 N3 原始 cache rows 四行 batch 并要求 batch peers 为 `train/original`，用 loop-global index 对齐缓存；候选复算独立地对 synthetic vectors 归一化。协议、抽样和阈值不变，新运行目录不覆盖 attempt-04。
