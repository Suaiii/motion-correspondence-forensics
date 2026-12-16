# 当前工作计划 · 2026-12-16

目标是提出面向社媒传播的 SNN 视频伪造检测方法，近期投稿目标为 IEEE ICME 2027。研究约束见 [BRIEF](../research/BRIEF.md)，进展与证据见 [STATE](../research/STATE.md)。

[12 月 4 日起的项目进程](../research/records/2026-12-04-snn-propagation/README.md) · [下一项实验的方案](../research/records/2026-12-04-snn-propagation/PLAN.md)

## 12 月 16 日 · 结项决定与下一步

**2026-12-16 · A-R2 和 B6 已结项。** [总控复盘](../research/records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR2_B6_20261216.md) · [独立复算](../research/records/2026-12-04-snn-propagation/joint-ab/AR2_B6_REPLAY_20261216.json) · [下一步](../research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261216.md)。保留 399 个训练祖先、B4 D 原头和匹配连续臂。结束单次编码条件与当前均值池化，不追加 M 或延长训练。先分清来源与原生格式的影响，再判断改造时序主干的必要性。

[B7 监督初始化审查](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B7.md) · [A-R3 新材料资格审查](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_AR3.md)。B 先核查 N3 监督来源、内容重合、采样协议和同一份权重在两臂的兼容性。A 有新增独立开发材料再启动。由用户手动发起。新的训练与评分须另行登记。需要扩容即停。E2 不放行，封存集、E1b、CRF 38 和平台上传继续关闭。

**并行工程任务：训练加速。** E2 起分段记录整轮耗时；另用 GPU 空档定位反向热点并短测一个优化。已通过[同机吞吐和数值复验](../research/records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)。[常规入口](../research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)已通过 8 步等价复验，可显式启用候选和切回原版；默认仍是原版，本轮不启动长训。详见[计划中的训练加速验收](../research/records/2026-12-04-snn-propagation/PLAN.md#工程任务缩短实验周转与训练时间)。

[完整方案与停止条件](../research/records/2026-12-04-snn-propagation/PLAN.md)是开跑依据。保留 SNN 方法主线；本轮不启动监督迁移。旧排期与讨论稿不触发训练。

2026-12-12 执行决定：[输入管线结项](../research/records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)已验收零相位修复，但独立共同网格物理偏移与等剂量均未放行。不在现有材料上启动 E1b 或扩大 E2，优先补可核验的匹配开发配对。

2026-12-12 决定：[独立 RGB 微扰复验](../research/records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)支持优先查输入 LIF 阈值裕量到融合层的误差传播，尚不支持直接改模型。真实传播保持未准入，待补一类可追溯原生配对。

2026-12-13 已采用：[夜间复验](../research/records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)后保留 918 步作开发参照，不扩大长训；固定权重 LIF 确认组继续封存，实际传播等待可追溯的同源材料。
