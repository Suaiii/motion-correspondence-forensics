# B8 attempt-03 失败现场 · 2026-12-18

## 内容检索

- 运行提交：`065c14ed72290f1824f176a20906155f0199b5a9`；运行号 `b8_screen_replay_v1/attempt-03`。
- 完成 24 个构造媒体和 96 个当前干扰项解码；成功为 24 个控制视图编码向量，分别使用 N3/B4 两套采样。
- 盲态候选生成器已输出 candidate routes，含合成候选行；但 independent verifier 输入漏传 synthetic `candidate_row`，导致 union 复算抛 `KeyError`。私有阳性真值映射在独立复算成功前并未写入。
- 因此 attempt-03 的候选集合与路由不具备验收效力；其全部文件只作失败诊断，attempt-04 必须重新生成并复算。

## 固定输入回放

- 15 行身份、PTS、B4 RGB SHA 与特征回放报告均生成。B4 9/9 `original_rgb_sha256` 匹配，五路 CUDA 像素在同设备逐位相同；但 CPU 五路像素与旧缓存仍超 `1e-6`（N3 max `2.8610e-6`，B4 max `7.6294e-6`）。
- N3 CUDA 特征与缓存比较 max absolute `3.2282e-4`，cosine `0.999999999924`；未通过原 GPU 门槛 `max≤1e-4`、cosine `≥0.99999`。其中两路局部轨迹图 max `3.2282e-4`，五路 CUDA pixel max `2.8610e-6`、video vector max `7.6294e-6`、trajectory summary max `1.5497e-5`。
- B4 的五路像素、局部轨迹、video embedding 和 trajectory 汇总全部与缓存相同（max delta 0）；B4 RGB SHA 与原 `prepared.json` 一致。
- 该报告**不是 N3 原生产路径等价回放**：缓存生产器明确使用 `--cache-batch-size 4`，attempt-03 仍逐行运行 N3。六个查询行的缓存四行 batch peer 均为 `train/original`；attempt-04 将按原全局行号重建这些 exact four-row batches，重新对照选中行。
- GPU 使用公共 `gpu-exec` helper SHA `d9d484…`，运行中多次取得并释放同一张 RTX 3080 Ti 锁。无训练、权重更新或 detector scores。

## 判断与下一步

B7 输入门仍未通过，不能将小误差归为可忽略差异。B4 同设备路径通过，CPU 对旧缓存仍超原阈值；N3 路径尚需 exact-batch replay 区分 batch 数值效应与旧缓存路径差异，但不能追改 B7 阈值。attempt-04 将重跑完整筛查/独立复算与 N3 exact four-row batches；失败时仍不放行。
