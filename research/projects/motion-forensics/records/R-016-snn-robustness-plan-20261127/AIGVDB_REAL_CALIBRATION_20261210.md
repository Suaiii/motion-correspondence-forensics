# R-016 AIGVDBench 独立真实校准阶段回执

2026-12-10，北京时间。主实例运行目录 `runs/r016_temporal_20261210/real_cal_aigvdb_v1/`。本阶段从 AIGVDBench 官方 test split 中构造独立真实阈值校准集，对种子 17、29、43 的连续、ATan、双倍尺度 SNN、统计头、冻结语义头和等权融合冻结 1%/5% 阈值，并迁移到原 N3 开发评估集观察真实误报和生成召回。

## 校准集资格与特征

- 固定 AIGVDBench revision `bf48acaa4920990af3dd2a511ea88e63354df305`。官方 Split 文件共有 train 12,952 个、val 2,951 个、test 2,953 个唯一来源 ID。删除同时落入 train 或 val 的 474 个 test 来源后，再从已下载真实片筛选。
- 校准清单共 325 条真实视频、325 个唯一 YouTube 来源祖先。候选前缀逐条核对官方 test 文件名和下载回执 source ID。另剔除 N3、N2、H1 PTS 样本和 H3 响应里已使用的来源。325 个最终校准来源与这些 R-016 既有来源无交集。每段视频原媒体 SHA256 在清单构造时复验。
- 清单 SHA-256 为 `ea458c23f44f9c29b4ab521289d42a8b224b51d58c90946240cb381a07576c0c`。按同 N3 的 `matched_3fps` 原生 PTS 采样，4 张不同源帧重复到 8 步，X-CLIP revision `d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6`。特征缓存 SHA-256 为 `a65afd8070e179f389b000ea994340bfe29ae8b80e1435ce4d01867d11e258fa`，编码权重 SHA-256 为 `b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e`。
- 325 个真实校准分数以排序阈值冻结 1% 与 5% 工作点。每个头在校准集上的实际误报率分别为 `3/325 = 0.923%` 与 `16/325 = 4.923%`。阈值和逐片分数只保存在云端。

## 阈值迁移结果

下表是三种子均值。误报和召回均在已使用过的 N3 开发评估集测量，不能当作独立假样本评估。祖先 bootstrap 按每个训练种子与工作点重采样 2,000 次，区间条件于已训练权重。逐种子阈值、分来源召回和配对区间见 JSON 回执。

| 判决头 | 校准目标 | 校准集实际 FPR | N3 开发 FPR | N3 开发召回 |
|---|---:|---:|---:|---:|
| 双倍尺度 SNN | 1% | 0.923% | 0.011% | 3.67% |
| ATan SNN | 1% | 0.923% | 0.019% | 3.76% |
| 冻结语义 | 1% | 0.923% | 0.356% | 6.74% |
| 等权融合 | 1% | 0.923% | 0.048% | 13.15% |
| 双倍尺度 SNN | 5% | 4.923% | 0.122% | 12.05% |
| ATan SNN | 5% | 4.923% | 0.078% | 10.14% |
| 冻结语义 | 5% | 4.923% | 3.115% | 25.22% |
| 等权融合 | 5% | 4.923% | 0.278% | 25.53% |

OpenVidHD 独立校准池的同项均值为双倍尺度 SNN 在 1% 目标下 N3 FPR/召回 `.015% / 2.89%`，5% 目标下 `.107% / 10.83%`。两个不同真实来源校准池迁回 N3 都给出远低于目标的 SNN 单路误报率和较低召回，提示 N3 的真实分数分布与两类外部真实池存在明显迁移。统计 MLP 在这两个校准来源上套回 N3 后反而超过目标误报，说明源域漂移也依赖判决头。

## 判定与区间更正

该阶段通过了真实校准池来源筛选、唯一祖先清单、原媒体哈希、PTS 抽帧、特征提取、阈值冻结与 N3 阈值迁移计算。它没有新的生成评估祖先，因此未完成独立时序判别验收。主干三种子长预算宏 AUROC 均值 `.8307` 仍低于约 `.85` 门槛，传播评测与压缩探针门控不启动。

复核发现先前版本评分脚本的祖先 bootstrap 区间把真实和生成的命中数合并为同一分子，导致 FPR 与召回区间无效。点估计和校准阈值未受影响。本回执以 `transport_metrics_v3.json` 重算，修正后分别聚合真实误报和生成命中再按祖先重采样。OpenVidHD 结果也已用同一修正生成 `cross_source_metrics_v4.json`。旧的 `transport_metrics_v2.json` 与 `cross_source_metrics_v3.json` 保留在云端，但其区间字段被本次结果取代。类分离 bootstrap 合成检查和完整评分均通过。

## 复现与产物

运行命令为 `PYTHONPATH=independent_long_seed17_v1:../r016_training_20261201/code /root/miniconda3/bin/python real_cal_aigvdb_v1/score_external_real_calibration.py real_cal_aigvdb_v1/calibration_features.pt . real_cal_aigvdb_v1/transport_metrics_v3.json real_cal_aigvdb_v1/calibration_scores_v3.jsonl --bootstrap 2000`。长预算 SNN、语义与统计权重、N3 预测均沿用 R-016 对应长预算回执。

- 特征缓存、真实来源媒体、逐片模型分数、阈值和模型权重保存在云端 `runs/r016_temporal_20261210/real_cal_aigvdb_v1/` 与既有长预算运行目录。
- 聚合机器可读结果见 [AIGVDB_REAL_CALIBRATION_20261210.json](AIGVDB_REAL_CALIBRATION_20261210.json)。原媒体和模型权重未进入 GitHub。
- 首次完整评分写出分数 JSONL 后，因回执尝试读取不存在的同目录训练脚本副本而退出。原文件保留未覆盖，补齐源码副本后使用新版本名重跑并完成，云端 `scoring.log` 与 `scoring_v3.log` 记录两次尝试。
