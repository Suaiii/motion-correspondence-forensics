# R-016 OpenVidHD 跨来源校准阶段回执

2026-12-10，北京时间。主实例 `/root/autodl-tmp/cvpr27`，运行目录 `runs/r016_temporal_20261210/real_cal_openvid_manifest_v2/`。该阶段在已通过来源身份审计的 OpenVidHD 候选中，排除两对近似片涉及的 4 个片段，形成 1,004 个唯一来源祖先的真实校准池。逐条视频 SHA256、原生 PTS、解码和完整特征只保存在云端。

## 通过的执行与数据条件

- 官方 OpenVidHD 固定版本索引中的 1,008 个候选与 AIGVDBench 官方测试来源 ID 对应，且与 N3 祖先及既有开发回执无来源 ID 或文件哈希重合。两对池内高相似视频的 4 个 clip 被排除，剩余 1,004 个 source ID 唯一。官方成员索引未提供原始来源 URL 或源媒体哈希，身份核验依赖官方文件名前缀与 AIGVDBench `source_video_id` 一致。
- 云端生成 1,004 行仅真实、仅 calibration 的清单，SHA-256 为 `84c62d63887da52fde5b63a376bb467848f4c19a48cc650773b449d99ac518df`。每行记录 `youtube:<source_id>` 祖先、原视频 SHA 及同 N3 的 `matched_3fps` 策略。
- 云端提取成功。每段按原生 PTS 在 1 秒物理窗口选 4 张不同源帧并重复成 8 步，缓存 SHA-256 `21ba94a3cdc41e21d867586685bb2c3d539b5f98b9d52c1ac83c5106a32fefaf`。编码使用 X-CLIP revision `d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6`，权重 SHA-256 `b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e`。云端 cache receipt 记录 `clips=1004`、`ancestors=1004`、`unique_source_frames_per_clip=4`、`repeated_steps_per_clip=4`。
- 三个既有长预算种子的连续、ATan、双倍尺度 SNN、统计头、冻结语义头以及按 OpenVidHD 真实分数标准化的等权融合均已评分。每个头分别以该 1,004 真实来源阈值冻结 1% 和 5% 目标点，再应用到各自 N3 开发预测。分数与完整逐种子祖先配对区间只留云端。

## 跨来源阈值迁移结果

下表为三种子均值。`N3 FPR/召回` 是将 OpenVidHD 阈值迁移到原 N3 开发评估上的观测值，不是 OpenVidHD 真实校准池本身的准确性，也不是独立测试集结果。OpenVidHD 校准池上的实测误报按排序阈值为 1% 目标时每头约 `0.996%`，5% 目标时每头约 `4.980%`。

| 头 | 目标 | N3 FPR | N3 召回 |
|---|---:|---:|---:|
| 双倍尺度 SNN | 1% | 0.015% | 2.89% |
| ATan SNN | 1% | 0.019% | 3.57% |
| 冻结语义 | 1% | 0.726% | 9.83% |
| 等权融合 | 1% | 0.037% | 11.58% |
| 双倍尺度 SNN | 5% | 0.107% | 10.83% |
| ATan SNN | 5% | 0.074% | 10.05% |
| 冻结语义 | 5% | 3.400% | 26.83% |
| 等权融合 | 5% | 0.244% | 24.17% |

SNN 单路阈值在换域真实集上选定后，迁回 N3 时比目标误报率保守许多，伴随较低召回。各头阈值、逐种子结果与配对区间见云端 `cross_source_metrics_v4.json`。每个训练种子使用 2,000 次 N3 开发祖先 bootstrap。经修正的尺度减 ATan 召回差区间在 1% 点下，种子 17 和 29 跨零、种子 43 为负；5% 点下只有种子 29 为正，种子 17 和 43 跨零。

## 未通过与后续限制

- 此阶段通过候选资格、清单、特征提取和分数计算，但没有形成独立真实确认集。所有假样本召回与主要跨来源误报估计仍来自 N3 开发评估集。校准来源和 N3 评估域异质，表现为阈值强烈迁移漂移。
- 主干门槛仍未通过。长预算双倍尺度 SNN 三种子宏 AUROC 均值 `.8307`，低于约 `.85`。受控传播评测与压缩探针门控不启动。
- 独立统计 MLP 的 OpenVidHD 阈值迁移表现为 N3 目标点误报明显偏高，提示校准分数分布也随真实来源变化。OpenVidHD 源媒体原始 URL/hash 缺失，保留身份链证据边界。该池原生为 1080p H.264、23–30fps 异质源，尽管抽帧与 X-CLIP 预处理对齐 N3，采集几何和编码管线未完全匹配。

完整聚合见 [机器可读回执](OPENVIDHD_CROSS_SOURCE_CALIBRATION_20261210.json)。完整缓存、逐片预测、阈值、运行日志、分数 JSONL 与原视频均留在云端目录 `runs/r016_temporal_20261210/real_cal_openvid_manifest_v2/`。清单准备、缓存和评分代码随本阶段提交同步。对应代码 SHA-256 分别记录在机器可读回执中。云端先执行 `environment/venv/bin/python research-code/snn_mast_baseline/prepare_openvidhd_calibration_manifest.py <verified_clip_links.jsonl> <candidates.jsonl> <matches.json> <identity_audit.json> calibration_manifest.jsonl calibration_manifest_receipt.json`，再执行 `environment/venv/bin/python research-code/snn_mast_baseline/cache_real_calibration_cohort.py calibration_manifest.jsonl calibration_features.pt calibration_features_receipt.json --checkpoint /root/autodl-tmp/cvpr27/cache/xclip-base-patch16-d6184e3 --cache-batch-size 4`。云端评分命令为 `PYTHONPATH=independent_long_seed17_v1:../r016_training_20261201/code /root/miniconda3/bin/python independent_long_seed17_v1/score_openvidhd_calibration.py real_cal_openvid_manifest_v2/calibration_features.pt . real_cal_openvid_manifest_v2/cross_source_metrics_v4.json real_cal_openvid_manifest_v2/openvidhd_scores_v4.jsonl --bootstrap 2000`，脚本 SHA-256 为 `2a7dfd06da7399c0206f191d8aa72fe0be53fe5ab9effc235e9e25d7bfe8342a`。

## 现有候选池的独立评估资格

对主实例上其它已下载候选池做了只读来源筛查。历史扩展清单有 1,500 条 OpenVidHD 真实片和 1,500 条 AIGVDBench closed-source test-only 生成片，2,998 条通过文件级 QC。其 upstream-origin 回执仍标记来源祖先未验证，且 1,500 条真实片中有 202 个源 ID 与上游训练集重合、56 个与验证集重合；生成侧没有源 ID。它不进入独立确认评估。该清单的官方 split clip 名称不构成祖先级独立证据。

另一个历史 `mech4fps` 清单共 267 条，90 条真实、177 条生成，所有行都标记 ancestry unknown 和 upstream terms pending。`candidate200` 只有生成样本且祖先未知；`combined_candidate130` 只有 30 条已核验 CC0 真实样本，其余 100 条为祖先未知生成样本。当前主实例这些候选均未提供一个通过来源与授权核验的独立平衡时序确认集。清单 SHA、计数和判定摘要记录在本页 JSON 回执中。

## 区间计算更正

后续复核发现先前 scorer 的 bootstrap 把真实与生成样本命中数合并为同一分子，导致逐类 FPR 与召回区间无效。阈值与点估计未受影响。本记录以 `cross_source_metrics_v4.json` 的修正版区间为准，重新分别聚合真实误报、生成命中后按祖先重采样。类分离 bootstrap 合成检查通过。`cross_source_metrics_v3.json` 保留在云端，但区间字段已由 v4 取代。
