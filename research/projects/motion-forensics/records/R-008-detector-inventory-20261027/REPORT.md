# 检测器库存与论文准备度纠正

日期：2026-10-27，Asia/Shanghai。

上一轮回答把“当前可用于主张的结果”误说成“现有检测器总量”。实际库存明显更多，但需要按证据状态分层。

## 1. 已有分类分数的检测器/模型族

| 族 | 实际完成 | 代表结果 | 证据边界 |
|---|---|---|---|
| DINOv2 ViT-B/14 + 轻量头 | pair2 冻结迁移有 6 个 arm：semantic_duplicate、time_std、time_delta、two_view_erm、paired_consistency、shuffled_consistency；2 个生成器留出、5 个 seed | ModelScope 均值约 0.775/0.821/0.843/0.861/0.817/0.852；VideoCrafter2 约 0.886/0.859/0.895/0.907/0.909/0.929 | 外部开发、来源/祖先仍是代理，不是最终确认；时间间隔控制达到两组 AUROC=1，不能把增益当生成机制 |
| DINOv2 原生/共同物理时间采样 | native16 与 time-grid 的 semantic/delta/velocity 以及成对复核 | time-grid 后 ModelScope 约 0.840–0.858，VideoCrafter2 约 0.856–0.863；delta 增益区间跨 0 | 采样、覆盖和时间点同时改变；机制门未通过 |
| Dense DINO baseline（AL145） | semantic、semantic_delta、semantic_velocity | AEGIS external holdout：0.741、0.720、0.799；同分布审计 0.954、0.985、1.000 | AEGIS 已暴露；正式门未通过；7 条 held Sora 全为 fake，AUROC 未定义 |
| STALL 官方 DINOv3 路线 | ComGenVid 官方预计算表示 | 全集 0.85245；与本项目 150 个重合 ID 为 0.82280 | 不是同骨干、同采样、同训练协议，不能做公平排名 |
| Correspondence / alignment / order / fusion | phase2、alignment_gate、order_gate 多个固定控制与融合臂 | phase2 外部开发 fusion 0.6056，correct 0.6022，fractional 0.6434；alignment_gate 多个臂约 0.72–0.923；order_gate 约 0.715–0.915 | 历史开发池；强基线与来源独立协议未闭合 |
| CNN/GRU 小型时序 pilot | frame_mean、raw_temporal、aligned_temporal 等多 seed | 24 样本 pilot 约 0.57–0.83，规模过小 | 仅管线与架构诊断，不是主流复现或论文证据 |
| SNN/LIF/VideoOSN 候选 | AL132、AL134、AL136、AL138、AL140、AL142，多 seed 对最强基线配对比较 | AL140 平均 Δ=-0.169；AL142 Δ=-0.069；AL138 Δ=-0.045；AL136 Δ=+0.039（CI 跨 0）；AL134 controlled Δ=-0.100 | 候选方法试点均未通过正式门；不能与主流公开方法公平比较 |

因此，已经有的是**一个 DINO 系列多臂基线、若干时序/对应关系变体、STALL 外部参考、轻量神经 pilot 和 SNN 候选**，并非只有此前表格里的几行。

## 2. 只完成特征或接口、没有分类成绩的部分

- overnight GPU DINO：27,000 条特征提取完成，但 `classification_metrics_computed=false`。
- GPU RAFT：1,000 条特征/运动量提取完成，但没有分类成绩。
- Vript DINO 组和成员采样：特征/输入资格完成，分类指标未计算。
- D3、ReStraV、WaveRep、RIFT、G2VD、DCPT、MAST：当前记录中是计划、输入合同或待复现项，没有可用于论文表格的本地公平结果。
- OR1/AL15–AL32 大量工作是数值、匹配、readout、误差界和接口合同验证，没有真实视频分类器训练或 AUROC；不能把这些包计为新增检测器。

## 3. 为什么仍未达到论文发表前提

不是模型数量不足，而是证据链还缺关键闭环：

1. **公平强基线表未完成。** DINOv2、STALL、D3、ReStraV、WaveRep 等没有在同一来源隔离、同一输入合同和同一训练预算下完成横向比较。
2. **来源独立测试未完成。** 目前主要是已暴露数据、生成器留出或来源代理分组；没有冻结后、来源独立、生成器确实未参与训练的最终确认成绩。
3. **OVPI 主实验尚未运行。** 还没有在合格锚点上完成 O+V 与 O+P 的等预算配对训练，更没有 I2V 的受控扩展。
4. **混杂对照不完整。** 时间间隔、编码历史、画质、运动幅度和生成成功率仍可能解释部分优势。
5. **数据资格仍未落到逐样本。** R-005 逐样本验收通过数为 0，300 来源也未冻结。

所以正确表述应是：**已有相当多的探索性检测器和变体，足以支撑方法筛选与失败分析；但还没有形成可发表的统一主流检测器比较表，也没有足以支撑 OVPI 机制主张的独立确认结果。**

下一步不是继续无边界增加模型，而是固定一套主流强基线（至少 DINOv2、STALL参考、一个原生视频方法复现），在同一批合格来源和独立 dev_test 上重跑，再进入 O+V/O+P 比较。
