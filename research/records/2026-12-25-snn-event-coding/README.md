# 多来源八帧开发训练与复核

**27 个模型已完成，历史项 T 未晋级。** [研究判断与证据](REVIEW_20261225.md) · [中文主图](control/working_point.png) · [低运动误报图](control/full_comparison.png) · [交互页生成和复算](control/REPLAY.md)。服务器实验号 `snn_event_20261225_v1`。

| 要查什么 | 直接入口 |
|---|---|
| 单路、融合、主要误报目标和附录 1% 目标 | [120 行汇总](control/full_metrics.csv) · [逐源和逐种子整数](control/source_counts.csv) · [缩放共同原片及逐源排序](control/scale_counts.json) |
| 原片与处理差、种子稳定性和去来源检查 | [300 行配对结果](control/intervals.csv) · [两实现对账](control/compare.json) · [错误交换](control/transfers.csv) |
| 同片检出是否保留，能否补语义漏检 | [共同原片命中分解](control/retained_summary.json) · [等误报重叠](control/overlap_summary.json) · [互补得失](control/rescues.csv) |
| 输入与神经元是否生效 | [首层写入和切档](control/INPUT.md) · [训练诊断](control/health.json) · [分数位移](control/drift_summary.json) · [运动分层](control/motionfull_summary.json) |
| 是否依赖外圈、训练到底用了多久 | [108 行遮挡对照](control/masks.csv) · [遮挡分层](control/mask_groups_summary.json) · [150 段进程用时](control/wall.json) |
| 训练、数据和代码版本 | [实际执行与工作点](control/README.md) · [版本与命令](control/REPLAY.md) · [独立材料盘点](b/TRANSFER.md) |

汇总表中率和差均为 **0 至 1 的比例或相应的有符号差**；与正文百分数或百分点对照时乘 100。`clean` 为原片全量，`clean_crf32`、`clean_scale` 是各处理共同原片；`fusion` 是与全局语义头等权融合。以下为开跑前材料核对，实际入组以执行回执为准。

2026-12-25 · [实验设计（已采用）](PLAN.md) · [运行合同](run.json)。下列先导检查仅清点旧开发材料和算力，不是正式训练的样本数或结果。视频头、原生解码、模型成绩是三类证据。

**可直接研究多来源，但真片要另划。** 用现有 K400 按视频祖先重新留出真片，从零训练 K400 / Pika 模型，测 9 个具名来源，WildScrape 混合组另报。旧 N3 已经接触过这些片，故只作开发。保留原 MSR-VTT 的 4 帧历史对照，不把它用作 8 Hz 真片。没有证据说换真实集带来的分数变化来自帧率。

## 两项只读核对

输入：[N3 最终清单封签](../R-016-snn-robustness-plan-20261127/LONG_BUDGET_THREE_SEED_20261210.json)，38,044 行，SHA-256 `0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838`。云端项目下 `runs/r016_training_20261201/n3/manifest.jsonl`。历史的 100/9,900 版校准/开发真片数不用于此次核对。以下 Python 脚本由云端 `/root/miniconda3/bin/python -B` 在 CPU 上执行，只输出汇总。

1. [取样脚本](feasibility/span.py) → [448 条分层汇总](feasibility/span.csv)。每个切分×来源用 `audit-20261225:` 加样本 ID 的 SHA-256 升序前 32 条，逐片核对文件 SHA。首张起取 `i/Hz` 秒最近原生帧，平局用较早帧；`span` 需覆盖末时刻，`pts` 再要求各时刻不同、最大误差不超过半个网格，`rgb` 再要求解码 RGB 哈希不同。不同画面不等于独立证据，也不能直接按哈希删掉静止真片。
2. [视频头脚本](feasibility/pools8.py) → 前表 [28,044 条视频头](feasibility/pools8.csv)，后表 [格式交集](feasibility/overlap.csv)。全清单样本键、名义祖先键、已登记文件摘要各自唯一；未全量重算媒体 SHA 或内容去重。跳过 10,000 条已知低帧率 MSR-VTT，仅计视频流 `average_rate ≥ 8`、申报帧数 ≥8 且时长 ≥7/8 秒的候选。缺失字段不算通过；不以头信息替代实际 PTS 或筛掉可解码的候选。交集按精确有理帧率、宽、高和解码器名称分层，逐层取双方较少条数再相加，无放回；每个来源单独计算，含全部 K400 候选，尚未扣训练/校准。不是内容配对。

| 旧开发分组 | 8 帧 @ 8 Hz 不同 PTS / 不同 RGB | 8 帧 @ 3 Hz 不同 PTS / 不同 RGB | 8 Hz 视频头候选 / 清单 | 与 K400 格式一对一上限 |
|---|---:|---:|---:|---:|
| K400 | 32 / 32 | 32 / 32 | 9,720 / 9,780 | — |
| Pika | 32 / 32 | 32 / 32 | 9,780 / 9,780 | 0 |
| MSR-VTT 两切分合并 | 0 / 0 | 64 / 62 | 未普查 | — |
| 9 个具名来源合并 | 288 / 288 | 145 / 145 | 7,616 / 7,616 | 仅 Sora 22 |
| WildScrape | 25 / 24 | 23 / 22 | 609 / 868 | 16 |

8 帧 @ 3 Hz 要覆盖 7/3 秒，Crafter、HotShot、MoonValley、MorphStudio 的抽样各 0/32 够长，Lavie 17/32。改为 6 帧 @ 3 Hz，HotShot 仍 0/32，Crafter 3/32。直接拉长首窗会选择性失去来源。另一方面，Pika 有 9,723/9,780 条标称 24 fps；HotShot、Show_1、MorphStudio、ModelScope 各 700 条全为 8 fps。**名义格式可分不代表实际网络靠格式判假**，但足以排除在当前库做大规模严格格式配对的设想。

## 算力决策：先用一张卡

2026-12-25 06:04:58 UTC 服务器实查：一张 RTX 3080 Ti，12,288 MiB，当时无计算进程，数据盘可用 63.94/350 GiB。[调度器](../../../research-code/snn_mast_baseline/snn_ab_shared.py#L50)共用一把锁且取第一个 GPU UUID。原样加卡仍串行。

`snn/retention-b` 在 `e814e4c:research/records/2026-12-24-snn-retention/b/tables/training.csv` 的 36 行合计纯训练 14,417.25 秒，服务 15,354.14 秒，PyTorch 分配峰值各 2,160,102,912 字节（约 2.01 GiB，不是整卡占用）。包含额外前向，最慢约 92.2 样本/秒；[旧 B4](../2026-12-04-snn-propagation/optimization-b/REVIEW_B4_20261214.md)中位约 132.76。按历史吞吐作情景外推，不是本轮实测或总用时保证。

| 作业 | 训练访问量 | 单卡纯训练估计 |
|---|---:|---:|
| 3 编码 × 2 输入 × 3 种子 | 216 万 | 4.5–6.5 小时 |
| 加 S/T 全连续 × 3 种子，总 24 个模型 | 288 万 | 6.0–8.7 小时 |

未含验片、重编码、特征、预测、额外强基线或复核。每条基础 FP32 特征 `(8×7×14×14+512+16)×4` 字节，38,000 条记录约 1.63 GiB，另算模型、临时视频和断点。启动前按 128 条分层样本实测端到端时间、峰值、临时文件增长和可用空间，给出整批预测；需扩容即停报。不用显存余量推算利用率。第二张卡只在缓存就绪、确有并行任务、单卡实测不能满足交付时间后考虑；先改逐卡锁和输出隔离，按独立模型并行。
