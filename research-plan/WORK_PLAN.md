# 当前工作计划 · 2026-12-23

**12 月 23 日 · 待手动启动。** [START / A-R7：只交换过去两个事件](../research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/GOAL_A.md) · [OPTIMIZATION / B11：复选对照与真片约束](../research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/GOAL_B.md) · [本批协议](../research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/PLAN.md) · [配置](../research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/ROUND.json)。A 冻结推理，B 仅训练侧 CPU 预演，两线互不等待。本批不含重训和独立评测。

**12 月 23 日 · A-R6 与 B10 已结项。** [总控复核](../research/records/2026-12-04-snn-propagation/joint-ab/ar6-b10/REVIEW_20261223.md) · [逐片复算汇总](../research/records/2026-12-04-snn-propagation/joint-ab/ar6-b10/AUDIT_20261223.json) · [本轮协议](../research/records/2026-12-04-snn-propagation/joint-ab/ar6-b10/PLAN.md) · [路线图](../research/records/2026-12-04-snn-propagation/NEXT_RESEARCH_PLAN_20261222.md)。保留 B4 D 与匹配连续臂。阶段 2A 不放行，2B 仅进入设计讨论，未启动新训练。

[A-R5 与 B9](../research/records/2026-12-04-snn-propagation/joint-ab/ar5-b9/PLAN.md) 已结束。 下文为历史记录。

目标是提出面向社媒传播的 SNN 视频伪造检测方法，近期投稿目标为 IEEE ICME 2027。研究约束见 [BRIEF](../research/BRIEF.md)，进展与证据见 [STATE](../research/STATE.md)。

[12 月 4 日起的项目进程](../research/records/2026-12-04-snn-propagation/README.md) · [历次方案与当前入口](../research/records/2026-12-04-snn-propagation/PLAN.md)

## 12 月 21 日 · 已执行的行动

完成[冻结表示与拟合目标对照、独立复算、来源资格审查和合成回放](../research/records/2026-12-21-transfer-controls/README.md)。按[预注册停止条件](../research/records/2026-12-21-transfer-controls/PLAN.md)保留 B4 D 和匹配连续臂。停止推进 A18 配对候选，保留旧 A56 作为指定配方下的比较项。没有放行统计教师训练、真实逐层机制实验或新增实验队列。

## 12 月 20 日 · 已执行的整合与取舍

合并总控、机制和优化分支，保留各批原始版本。停止邻域读出、冻结末端条件残差和当前二值事件延迟三项方案。保留 B4 D 与匹配连续对照，增加 56 维统计头作为强制比较项。继续暂停 N3 初始化。详见[实验与复算](../research/records/2026-12-20-transfer/README.md)。[低误报训练方案](../research/records/2026-12-20-transfer/NEXT.md)为讨论稿，未进入训练队列。

## 12 月 17 日 · 历史结项决定

[A-R3 与 B7 已结项](../research/records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR3_B7_20261217.md)。保留 B4 D 原时序头 O、399 个训练祖先和匹配连续臂。先解决跨生成器漏检，独立来源与原生格式控制仍是归因前提。旧筛查工具和输入回放未通过，暂停 N3 监督迁移。结束已测的均值池化与单次重编码，不扩大同类试验。

[下一轮提案](../research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261217.md)单列待手动发起的任务。当时尚未开始后续诊断。需要扩容即停。E2 未放行，封存集、E1b、CRF 38 与平台上传继续关闭。

**并行工程任务：训练加速。** E2 起分段记录整轮耗时；另用 GPU 空档定位反向热点并短测一个优化。已通过[同机吞吐和数值复验](../research/records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)。[常规入口](../research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)已通过 8 步等价复验，可显式启用候选和切回原版；默认仍是原版，本轮不启动长训。详见[计划中的训练加速验收](../research/records/2026-12-04-snn-propagation/PLAN.md#工程任务缩短实验周转与训练时间)。

[完整方案与停止条件](../research/records/2026-12-04-snn-propagation/PLAN.md)为当时的开跑依据。保留 SNN 方法主线；本轮不启动监督迁移。旧排期与讨论稿不触发训练。

2026-12-12 执行决定：[输入管线结项](../research/records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)已验收零相位修复，但独立共同网格物理偏移与等剂量均未放行。不在现有材料上启动 E1b 或扩大 E2，优先补可核验的匹配开发配对。

2026-12-12 决定：[独立 RGB 微扰复验](../research/records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)支持优先查输入 LIF 阈值裕量到融合层的误差传播，尚不支持直接改模型。真实传播保持未准入，待补一类可追溯原生配对。

2026-12-13 已采用：[夜间复验](../research/records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)后保留 918 步作开发参照，不扩大长训；固定权重 LIF 确认组继续封存，实际传播等待可追溯的同源材料。
