# 当前工作计划 · 2026-12-13 双线执行，已采用

目标是提出面向社媒传播的 SNN 视频伪造检测方法，近期投稿目标为 IEEE ICME 2027。研究约束见 [BRIEF](../research/BRIEF.md)，进展与证据见 [STATE](../research/STATE.md)。

[12 月 4 日起的项目进程](../research/records/2026-12-04-snn-propagation/README.md) · [下一项实验的方案](../research/records/2026-12-04-snn-propagation/PLAN.md)

## 12 月 4 日批次 · 12 月 13 日起并行推进

**已采用，两个独立 Goal 待手动发起。** [交接合同](../research/records/2026-12-04-snn-propagation/AB_HANDOFF_20261213.md) · [A 机制 Goal](../research/records/2026-12-04-snn-propagation/mechanism-a/GOAL.md) · [B 优化 Goal](../research/records/2026-12-04-snn-propagation/optimization-b/GOAL.md)。原先等 E2、E1b 完成后才提高绝对性能的顺序取消；传播因果归因和正式测试的门槛保留。

1. **冻结参照。** 14 对 918 步权重和缓存只读；A 的原始头和阈值不受 B 改动。开跑前提交两线方案、运行号与判断规则。
2. **A 线：机制与来源。** 对同一冻结主干拆输入历史与末端位置，另行验收一条可核验的来源。先有材料，再按原 E2 评估双侧可比性；通过后才登记同片 E1b。不能据微扰或顺序干预直接宣称传播收益。
3. **B 线：绝对性能。** 优先检验门图空间信息损失与时序主干从零训练的限制。首轮只用 CPU 拟合冻结读出探针，清点训练增量、多窗口与兼容权重；再择一个变量做配对小试。数据扩展、完整预训练、融合与正则化分别决策。
4. **共享调度。** START 与 OPTIMIZATION 各自提交，使用同一 GPU 锁，原序特征由公共工具按需生成并复用，CPU 并行准备与统计。首对后估算双卡节省；若已具备双卡，验证旧锁兼容及按种子对分片后再启用。权重、特征、视频留云端；涉及扩容则停止报告。
5. **汇合条件。** 冻结入选版本及匹配连续臂，和原始基线在同一协议比较；区分通用性能收益和离散机制收益。实际传播仍待准入。

**并行工程任务：训练加速。** E2 起分段记录整轮耗时；另用 GPU 空档定位反向热点并短测一个优化。已通过[同机吞吐和数值复验](../research/records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)。[常规入口](../research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)已通过 8 步等价复验，可显式启用候选和切回原版；默认仍是原版，本轮不启动长训。详见[计划中的训练加速验收](../research/records/2026-12-04-snn-propagation/PLAN.md#工程任务缩短实验周转与训练时间)。

[完整方案与停止条件](../research/records/2026-12-04-snn-propagation/PLAN.md)是开跑依据。保留 SNN 方法主线；本轮仅评估时序预训练可行性。旧排期与讨论稿不触发训练。

2026-12-12 执行决定：[输入管线结项](../research/records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)已验收零相位修复，但独立共同网格物理偏移与等剂量均未放行。不在现有材料上启动 E1b 或扩大 E2，优先补可核验的匹配开发配对。

2026-12-12 决定：[独立 RGB 微扰复验](../research/records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)支持优先查输入 LIF 阈值裕量到融合层的误差传播，尚不支持直接改模型。真实传播保持未准入，待补一类可追溯原生配对。

2026-12-13 已采用：[夜间复验](../research/records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)后保留 918 步作开发参照，不扩大长训；固定权重 LIF 确认组继续封存，实际传播等待可追溯的同源材料。
