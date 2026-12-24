# SNN 视频取证：从独立时序判别到传播鲁棒性

> 2026-12-24 已结项：[最终判读与撤回范围](phase1/README.md)。本页所列旧任务不再派发。[新批次入口](../../STATE.md)

**2026-12-24 · [第一阶段全线结项](phase1/README.md)** · [复算结果](phase1/results.json) · [下一阶段讨论稿，未开跑](phase1/NEXT.md)。以下为各日记录。

**12 月 24 日 · A-R7 与 B11 已结项。** [总控复核](joint-ab/ar7-b11/REVIEW_20261224.md) · [逐片与逐批复算](joint-ab/ar7-b11/AUDIT_20261224.json) · [原协议](joint-ab/ar7-b11/PLAN.md)。保留 B4 D 和匹配连续臂。结束本轮顺序扰动；B 的复选对照可用，独立复验尚缺材料和对照。未启动 2A、2B 或传播。

**12 月 23 日 · A-R6 与 B10 已结项。** [总控复核](joint-ab/ar6-b10/REVIEW_20261223.md) · [逐片复算汇总](joint-ab/ar6-b10/AUDIT_20261223.json) · [本轮协议](joint-ab/ar6-b10/PLAN.md) · [路线图](NEXT_RESEARCH_PLAN_20261222.md)。保留 B4 D 与匹配连续臂。阶段 2A 不放行，2B 仅进入设计讨论，未启动新训练。

[A-R5 与 B9](joint-ab/ar5-b9/PLAN.md) 已结束。 下文为历史记录。

**2026-12-20 · 主线整合。** [A-R4 已停止](mechanism-a/AR4_REVIEW_20261218.md) · [B8 等待盲审](optimization-b/REVIEW_B8_FULL_SCREEN_20261219.md) · [跨生成器开发诊断](../2026-12-20-transfer/README.md) · [下一项建议](../2026-12-20-transfer/NEXT.md)。原实验和任务书按当时计划保留。

**2026-12-17 · A-R3 与 B7 已结项。** [复盘](joint-ab/REVIEW_AR3_B7_20261217.md) · [检测统计](joint-ab/TRANSFER_OPERATING_POINTS_20261217.csv) · [独立复核](joint-ab/AR3_B7_REPLAY_20261217.json) · 下一轮提案（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261217.md`）。未新增模型成绩。独立来源不足，N3 迁移仍暂停。保留 B4 D 原头 O。

START · A-R4（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_AR4.md`） 检验相邻帧的局部响应能否补回漏检。OPTIMIZATION · B8（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B8.md`） 修复检索并核验原生产路径。两份任务书执行进度见本页顶部。

**2026-12-16 · A-R2 和 B6 已结项。** [总控复盘](joint-ab/REVIEW_AR2_B6_20261216.md) · [独立复算](joint-ab/AR2_B6_REPLAY_20261216.json) · 下一步（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261216.md`）。保留原头，优先查跨域漏检。B7 监督初始化审查（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B7.md`） · A-R3 新材料资格审查（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_AR3.md`）。

[A-R1 与 B5 复核](joint-ab/REVIEW_AR1_B5_20261215.md) · [A-R2 任务书](joint-ab/GOAL_AR2.md) · [B6 任务书](joint-ab/GOAL_B6.md) · [共同输入](joint-ab/ROUND_TRANSFER_20261215.json)。

**2026-12-13 B1 v3 原协议（已执行）。** [B 线总汇](B_HANDOFF_REVIEW_20261213.md) · B1 v3 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_B1_READOUT_V3.md`） · [冻结参考值](B_READOUT_REFERENCE_20261213.json)。B 主分析 989、敏感性 993；A3 按原合同继续，跨线对照另用同一索引计分。下列为此前记录。

**2026-12-13 第二轮原合同（B 已由 v3 更新）。** [总控复核](AB_REVIEW_DEV996_20261213.md) · A3 积分消融 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_A3_DEV996.md`） · B1 读出恢复 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_B1_DEV996.md`）。统一使用[冻结 996 组](DEV996_PROTOCOL_20261213.md)，旧 1,000 组只用于回放。A 只补训关积分的匹配臂；B 先查近重复并以新号恢复 14 对读出。原分支权限、单卡锁与封存边界沿用。

批次起点：2026-12-04。整理至 2026-12-17。**独立 SNN 支路已过夜复验，保留 918 步。** 联合训练下的受控重编码已完成，跨域对照沿用 612 步单生成器训练，来源归因仍缺独立材料。

[过夜复盘与校准敏感性](REVIEW_AFTER_OVERNIGHT_20261213.md) · [交接合同](AB_HANDOFF_20261213.md) · 首轮 A 任务书（历史 `40ca274:research/records/2026-12-04-snn-propagation/mechanism-a/GOAL.md`） · 首轮 B 任务书（历史 `40ca274:research/records/2026-12-04-snn-propagation/optimization-b/GOAL.md`）

[当前状态](../../STATE.md) · [下一项实验与停止条件](PLAN.md) · [既有基线结项](../R-016-snn-robustness-plan-20261127/CLOSEOUT_20261212.md)

[修复版双臂配对复算](E2_PAIRED_REVIEW_20261212.md) · 已执行的微扰任务（历史 `40ca274:research/records/2026-12-04-snn-propagation/NEXT_GOAL_20261212.md`）

[历史三种子翻转方向复核](RGB_MICRODOSE_FLIP_REVIEW_20261212.md) · 历史 LIF 归因协议（历史 `40ca274:research/records/2026-12-04-snn-propagation/NEXT_GOAL_LIF_20261212.md`）

[14 对长训、独立微扰与固定权重 LIF 结项](OVERNIGHT_CLOSEOUT_20261213.md)：保留 918 步作开发参照；额外翻转跨种子，未证实净损失；不解封 LIF 确认组。

## 这批工作改变了哪些判断

| 时间 | 当时的问题 | 证据与决定 |
|---|---|---|
| 12/04、12/09 | 手里有哪些可重用材料？ | [两次同步](../../archive/cloud-sync/README.md)核对了已有 N3 训练、源码和快照。12/09 [修订实验设计](../R-016-snn-robustness-plan-20261127/EXPERIMENT_REVISION_20261209.md)。同步和设计都不记作新增训练。 |
| 12/10 | 拿掉语义融合，时序支路还能判别吗？ | 在 GenVideo 的 N3 缓存上，[调整块内尺度](../R-016-snn-robustness-plan-20261127/LONG_BUDGET_THREE_SEED_20261210.md)后，独立时序臂三种子、3,060 步宏 AUROC 为 **0.8307**，比原 ATan 高 0.0236。主干有可用信号，未过当时约 0.85 的工程门槛。 |
| 12/11 → 12/12 | 换成原生八帧后为何接近随机？ | [缓存复算](../R-016-snn-robustness-plan-20261127/CACHE_FIX_P0_20261212.md)查到特征和标签行错位。撤回三份旧判读，重建两份缓存，各抽检 70/70 正确。旧分数不参与比较。 |
| 12/12 | 修复后是主干有效，还是脉冲独有优势？ | [AIGVDBench 三种子、918 步](../R-016-snn-robustness-plan-20261127/P08_FOLLOWUP_20261212.md)：SNN **0.8127**，连续积分 **0.8147**，统计 MLP **0.7374**。八个块都有活动，单种子去块下降 0.0283。支持时序网络有用，尚不能把收益归给离散放电。 |
| 12/12 | 能否直接开始传播大实验？ | [采样审计](../R-016-snn-robustness-plan-20261127/SNN_OPTIMIZATION_REVIEW_20261212.md)发现原取帧与精确网格只在真实侧引起输入变化。先控制这个差异。节律探针还能看到真实运动，不能据其高分断定模型走捷径。 |
| 12/12 | 三类实际扰动是否可比？ | [E2 共同相位试运行](E2_PHASE_20261212.md)：三侧都实际改变，但共同剂量只覆盖 18/60，低于 24/60。未放行传播。见[汇总数据](E2_PHASE_RESULTS_20261212.json)。 |
| 12/12 | 维持训练语义能提速多少？ | [ATan 反向加速](TRAIN_SPEED_20261212.md)：同机吞吐提高 109.85%，100 步结果等价。见[A/B 与回放](TRAIN_SPEED_RESULTS_20261212.json)和[算子剖析](TRAIN_SPEED_PROFILE_20261212.json)。 |

复核入口：[零相位逐段回放](E2_REPLAY_20261212.md) · [共同支持诊断](E2_SUPPORT_AUDIT_20261212.md) · [常规训练开关复验](TRAIN_ENTRY_20261212.md)。

**读数口径：** 以上为开发宏 AUROC，不是准确率。批次前的 [N3 0.8177](../R-016-snn-robustness-plan-20261127/TRAINING_20261201.md) 是融合分数。0.8307 和 0.8127 都来自独立时序臂，但训练数据、取帧、步数和评估分母不同，不能相减衡量进退。

## 历史执行顺序与状态

| 顺序与状态 | 必须交付 | 交付后如何决定 |
|---|---|---|
| **A-R4 已停止 / B8 机器筛查完成** | 单一门图邻域量的冻结诊断，内容检索和生产回放修复 | [原头保留，补记旧候选，N3 迁移仍暂停](../2026-12-20-transfer/REVIEW_20261221.md) |
| **E2：试运行完成，未放行** | 同祖先真实、HunyuanVideo、Wan2.1 的原生时间戳、相位、重复帧和两侧输入变化；冻结分数的逐片变化与翻转表 | 只有一侧改变或没有共同可比区间时，停在数据修复。双侧可比才进入编码试验。若判别随相位控制消失，先修输入与训练。 |
| **E1b：同片压缩，未执行** | 同一批样本干净与 CRF 38 的配对结果，逐种子列出固定阈值下真实误报增量及生成召回损失 | 对离散和连续两臂比较变化量。若离散更脆弱，定位跨阈值失效；若更稳，复核是否跨种子、生成器成立；区间太宽就保持未决。 |
| **E1a 已定位 / 方法验证待定** | 一个由失效证据支持的结构改动，匹配连续对照、消融与未见传播条件验证 | 只有改善超出匹配对照且干净性能可接受，才推进独立复核和终测。没有可归因的差异时，先报告结果，不批量加臂。 |

**工程交付已验收：** [完整耗时、瓶颈与回放](TRAIN_SPEED_20261212.md)。本轮停止依据及五项研究判定见 [E2 回执](E2_PHASE_20261212.md#对本批五个问题的判定)。

首轮冻结主干，B 的轻量探针只在训练划分拟合。正式评测、备用祖先和完整自监督预训练均不在当前队列。同步回执按日期另存；后续只在出现新证据、撤回或改变方向时更新本页。

[本轮输入管线与传播准入结项](E2_FOLLOWUP_CLOSEOUT_20261212.md)汇总零相位修复、独立共同网格失败、训练入口复验与下一步。修复后的相位证据见 [E2 回放](E2_REPLAY_20261212.md)；原 E2 分数保留为历史对照。

[独立 RGB 微扰结项](RGB_MICRODOSE_V3_REVIEW_20261212.md)给出复验、量效边界和首个内部放大位置；[传播材料](PROPAGATION_MATERIAL_20261212.md)记录当前库存与补料缺口。
