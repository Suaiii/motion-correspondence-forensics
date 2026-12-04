# R-016 设计与基线交付

[实验设计、验收条件与公开资产核查](DESIGN.md)汇总了 H1–H4 的输入、对照、指标、判决和前置条件。新基线的服务器与本地入口见[代码说明](../../../../../../research-code/snn_mast_baseline/README.md)。

| 交付项 | 证据 |
|---|---|
| H1 五通道漂移 | [测量报告](../h1/REPORT.md)，逐样本读数见云端归档 `h1/samples.jsonl`、[O/V 配对差](../h1/ov_asymmetry.json) |
| H3 再压缩及码流探针 | [再压缩报告](../h3/REPORT.md)、[144 条码流测量摘要](../science_h4/stream_summary.json)、[独立复核](../independent_review/REVIEW.md) |
| H2 四结构臂 | [四臂原型数值测试](h2_software_checks.json)、12 组像素开发预测见云端归档 `science_outputs/runs/`、[七通道基线训练回执](paired_run)，逐样本预测见云端归档 |
| H4 诊断 | [门控协议](../science_h4/PROTOCOL.md)、24 组预测与回执见云端归档 `science_outputs/runs/snn_science_h4_20261128/train30/` |
| 复算与回执 | [36 组固定阈值审计](prediction_audit.json)、[开发指标摘要](pilot_metrics.json)、[合成视频入口测试](synthetic_smoke_metrics.json) |

H4 的 24 组均完成 30 轮及 2,880 次更新。此前本地只有 4 组，经服务器目录和文件回传核对，已补齐其余 20 组。完整复算显示 14 个非干净条件下，所有 24 组均为 FPR=0/4、召回=0/4。干净条件召回为 1/4 或 2/4。该结果没有验证新增门控的效果，码流与再压缩信号也未通过 H3 的解耦要求。

本包的开发结果使用同祖先原片与 VAE 重建。分配为 16 训练、4 校准、4 评估祖先。正式的 GenVideo 论文复现需其规定的 20,000 条训练项及十个测试生成来源。公开论文未提供可定位的同版本 MAST 代码。本地工程为基于附录的可运行重实现，已记录参数量、训练与协议差异。

新基线的三种子 GPU 试跑已结束。冻结 X-CLIP B/16，720 条已有开发视频完成解码与特征缓存。四个匹配臂各 4,986,535 个训练参数，另设 5,576,615 参数的跨时空 ANN 参考。共 15 组训练，每组 10 轮、80 次更新。对应权重留在服务器 `/root/autodl-tmp/cvpr27/runs/snn_mast_baseline_20261130/seed20*/`，公开骨干在项目 `cache/xclip-base-patch16-d6184e3/`。[运行回执](paired_run)和[固定阈值复算与二因素效应](baseline_summary.json)可本地查阅，完整逐样本预测见云端归档和服务器运行目录。

四个匹配臂的干净 AUROC 为 0.375–0.500，固定阈值召回为 0/4 或 1/4。退化下的臂间差距在这个评估规模上无法支持脉冲优势的主张。跨真实来源 FPR 需要另一真实来源的独立评估数据。服务器本次运行的生成器与评测器版本见[实际源码哈希](paired_run/sources_as_run.sha256)。交付版本在运行后补充 `real_source` 字段及按来源的 FPR 汇总，模型、特征提取和训练源码与运行哈希一致。全量低误报验证、论文 GenVideo 划分复现、实测信号驱动的 H4 仍属后续科学验证。

## 云端归档

主归档位于 AutoDL 研究服务器 `/root/autodl-tmp/cvpr27/archives/R-016/R-016-design-baseline-20261130.tar.gz`。同目录的 `contents.txt` 可查文件清单，`SHA256SUMS` 可核验归档。归档包含逐样本输出、训练回执、此前回传的像素模型权重、设计及源码快照。条目从项目根目录起算，记录表中列出的是 R-016 记录目录下的相对位置。

需要整包时可通过 SSH 读取，或在本机执行：

```bash
scp -P 48643 root@connect.westb.seetacloud.com:/root/autodl-tmp/cvpr27/archives/R-016/R-016-design-baseline-20261130.tar.gz .
```
