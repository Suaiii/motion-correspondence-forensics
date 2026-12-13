# 当前工作计划 · 2026-12-13 双线执行，已采用

目标是提出面向社媒传播的 SNN 视频伪造检测方法，近期投稿目标为 IEEE ICME 2027。研究约束见 [BRIEF](../research/BRIEF.md)，进展与证据见 [STATE](../research/STATE.md)。

[12 月 4 日起的项目进程](../research/records/2026-12-04-snn-propagation/README.md) · [下一项实验的方案](../research/records/2026-12-04-snn-propagation/PLAN.md)

## 12 月 4 日批次 · 12 月 13 日起并行推进

**A3、B1 已结项，A4、B3 为下一轮手动任务。** [双线复盘](../research/records/2026-12-04-snn-propagation/joint-ab/REVIEW_20261213.md) · [下一轮计划](../research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261213.md) · [A4 Goal](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_A4.md) · [B3 Goal](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B3.md)。

1. A4 复用 14 个种子四臂冻结权重，在 199 组交集区分保护、伤害与未决。无新材料不重复旧库存审核。
2. B3 在原头上仅扩训练覆盖，固定 918 步及 57,840 次访问，对照 399 与 484 组，主评测 989，993 看敏感性。先三种子两臂，结果过门才另议扩大。
3. 单卡优先完成 A 的短回放，B 可先准备增量。公共锁串行，不自动派发。需要扩容立即停下报告。
4. 实际传播仍缺原片、生成任务、首出可验证绑定。取得后先做盲验与 E2，共同支持通过再讨论 E1b。

**并行工程任务：训练加速。** E2 起分段记录整轮耗时；另用 GPU 空档定位反向热点并短测一个优化。已通过[同机吞吐和数值复验](../research/records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)。[常规入口](../research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)已通过 8 步等价复验，可显式启用候选和切回原版；默认仍是原版，本轮不启动长训。详见[计划中的训练加速验收](../research/records/2026-12-04-snn-propagation/PLAN.md#工程任务缩短实验周转与训练时间)。

[完整方案与停止条件](../research/records/2026-12-04-snn-propagation/PLAN.md)是开跑依据。保留 SNN 方法主线；本轮仅评估时序预训练可行性。旧排期与讨论稿不触发训练。

2026-12-12 执行决定：[输入管线结项](../research/records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)已验收零相位修复，但独立共同网格物理偏移与等剂量均未放行。不在现有材料上启动 E1b 或扩大 E2，优先补可核验的匹配开发配对。

2026-12-12 决定：[独立 RGB 微扰复验](../research/records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)支持优先查输入 LIF 阈值裕量到融合层的误差传播，尚不支持直接改模型。真实传播保持未准入，待补一类可追溯原生配对。

2026-12-13 已采用：[夜间复验](../research/records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)后保留 918 步作开发参照，不扩大长训；固定权重 LIF 确认组继续封存，实际传播等待可追溯的同源材料。
