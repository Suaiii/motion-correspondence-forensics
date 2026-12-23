# 当前研究状态 · 2026-12-23

**12 月 23 日 · 待手动启动。** [START / A-R7：只交换过去两个事件](records/2026-12-04-snn-propagation/joint-ab/ar7-b11/GOAL_A.md) · [OPTIMIZATION / B11：复选对照与真片约束](records/2026-12-04-snn-propagation/joint-ab/ar7-b11/GOAL_B.md) · [本批协议](records/2026-12-04-snn-propagation/joint-ab/ar7-b11/PLAN.md) · [配置](records/2026-12-04-snn-propagation/joint-ab/ar7-b11/ROUND.json)。A 冻结推理，B 仅训练侧 CPU 预演，两线互不等待。本批不含重训和独立评测。

**12 月 23 日 · A-R6 与 B10 已结项。** [总控复核](records/2026-12-04-snn-propagation/joint-ab/ar6-b10/REVIEW_20261223.md) · [逐片复算汇总](records/2026-12-04-snn-propagation/joint-ab/ar6-b10/AUDIT_20261223.json) · [本轮协议](records/2026-12-04-snn-propagation/joint-ab/ar6-b10/PLAN.md) · [路线图](records/2026-12-04-snn-propagation/NEXT_RESEARCH_PLAN_20261222.md)。保留 B4 D 与匹配连续臂。阶段 2A 不放行，2B 仅进入设计讨论，未启动新训练。

A `3f28d30`：清空输入历史使部分门图饱和；等 5% 误报未见召回从 18.57% 降至 6.57%，正常时序的独立贡献仍未确认。B `7e4221f`：同误报下 hard−D 为 H→W +4.25、W→H +0.10 pp，后者固定阈值误报增加 1.08 pp。hard−random 宏差 +3.32 pp，区间跨零。仅为开发证据。

[A-R5 与 B9](records/2026-12-04-snn-propagation/joint-ab/ar5-b9/PLAN.md) 已结束。 A `22270f1`：同格改对齐后等误报未见召回 −0.067 pp，未训练错配。B `f9b885b`：hard−D 固定阈值 +4.213 pp，W 方向误报 +1.079 pp。两者均未过原筛查，保留 D；后续诊断区分记忆和时间位置、困难选择和通用排序。 下文为历史记录。

**[12 月 15–21 日科研复盘](records/2026-12-21-transfer-controls/SYNTHESIS_20261221.md)。** 目前最稳定的问题是换生成器后 SNN 和匹配连续网络都少检出约 23 个百分点。撤回用旧统计头高分推断脉冲编码丢失证据的解释。低方差特征是否承载跨生成器线索仍是假设，尚无通过双方向检验的新算法。

**[冻结表示对照已结项](records/2026-12-21-transfer-controls/REVIEW.md)，保留 B4 D 原时序头和匹配连续臂。** `b7b72cd` 在服务器上完成 56 个冻结端点的 CPU 对照。[独立复算](records/2026-12-21-transfer-controls/INDEPENDENT.md)主判决分歧 0。统一读出规则后，输入统计候选未见召回 7.94%，原 SNN 18.85%，差 −10.91 个百分点 [−12.94, −8.88]。同一 SNN 末端改配对目标仅 +0.02 [−0.25, +0.29]。两方向均不支持统计表示优于末端的解释。

历史 26.09% 可复现，但同时改缩放和岭强度就降到 10.21%。[两项因素的区分方案](records/2026-12-21-transfer-controls/SCALE_PROPOSAL.md)仅讨论，未追加运行。[A 的回放](records/2026-12-21-transfer-controls/PROBE_CHECK.md)仅合成验收；[C 的来源审查](records/2026-12-21-transfer-controls/source/README.md)仍未找到严格合格的独立来源。不据此启动真实逐层归因、统计教师训练或平台传播。187 个备用祖先继续封存。[批次回执和脚本](records/2026-12-21-transfer-controls/README.md)

## 2026-12-20

**保留 B4 D 原时序头。** [开训前查新与三项任务](records/2026-12-20-transfer/PRIOR_ART.md)：建议先在冻结缓存上分开表示与学习目标，平行核查来源；双方向信号保留后才定位具体编码边界。末端 256 维投影的中心化理论秩至多 24。动态阈值已有直接先例，统计教师降为条件候选。已核对论文与公开清单；新探针和读出实验均为讨论稿，未开跑。

[本轮实验和推理入口](records/2026-12-20-transfer/README.md) · [方法讨论稿与停止条件](records/2026-12-20-transfer/NEXT.md) · [本地和服务器核验](archive/cloud-sync/2026-12-20/README.md) · [项目计划](../research-plan/WORK_PLAN.md)

| 已核实的问题 | 当前判断 |
|---|---|
| [跨生成器基线](records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR3_B7_20261217.md) | 989 组原片，实测真片误报 4.92%，SNN 已见与未见召回 42.15% 和 18.85%。单次重编码未确认离散优势。 |
| [A-R4](records/2026-12-04-snn-propagation/mechanism-a/AR4_REVIEW_20261218.md) | 邻域重合读出使跨域召回下降 1.04 个百分点，停止。 |
| [B8 全库核验](records/2026-12-04-snn-propagation/optimization-b/REVIEW_B8_FULL_SCREEN_20261219.md) | 978,338 对机器复算完成。CUDA 回放符合抽检，CPU 差异仍在。12 月 20 日 21:16 盲审 0/747，N3 初始化暂停。 |
| [新原型](records/2026-12-20-transfer/README.md) | 末端残差 18.60%，输入事件延迟 12.34%，均未过线。统计对照 26.09% 伴随 6.62% 误报。等误报后一个方向更差，不换主模型。 |

实际缺口为匹配来源和原生格式的独立开发材料。训练期纠错损失仅完成函数与软件验证。未启动新训练、平台传播、扩容或终测。187 个备用祖先继续封存。旧的 1,000、996、993、989 面板属于不同版本，不能累加。

## 历史状态 · 截至 2026-12-17

以下保留原时点的判断。A-R4 和 B8 的后续进展见上表。

**A-R3 与 B7 已完成资格检查，未新增检测成绩。** [总控复盘](records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR3_B7_20261217.md) · [工作点统计表](records/2026-12-04-snn-propagation/joint-ab/TRANSFER_OPERATING_POINTS_20261217.csv) · [云端复核](records/2026-12-04-snn-propagation/joint-ab/AR3_B7_REPLAY_20261217.json)。A `417dac2`，B `3492384`。A 未找到新的独立来源。旧 989 组严格原生三方共同支持为零。[FakeParts 清单](records/2026-12-04-snn-propagation/joint-ab/FAKEPARTS_METADATA_20261217.json)中 H 和 W 也没有与真片同宽高、同帧率的条目。来源与格式混杂仍未解除。

**保留 B4 D 原头和 399 个训练祖先，暂停 N3 监督迁移。** 117 个主干张量两臂均能加载。检索工具的中心裁剪和时刻匹配有误。用旧签名修正时间匹配后，原阳性从 2/6 变成 6/6，不能作为独立验收。更正 B7 的输入判断，B4 九条样本的归一化 RGB 哈希可核验且全部一致。15 条中有 12 条 CPU 像素残差超出原容差，GPU 七通道仍未复验。尚无新的错行证据。

**最主要的实测问题是跨生成器漏检。** [A-R2 与 B6](records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR2_B6_20261216.md) 使用同一批 56 个冻结模型。目标误报 5% 时，原片 SNN 实测误报 4.92%，同域与跨域召回分别为 42.15% 和 18.85%。等误报仍差 23.59 pp。连续臂也有相近损失。单次重编码未证实脉冲抗压缩，门前均值收益未达标。

**12 月 17 日的任务提案，后续已执行。** [新计划](records/2026-12-04-snn-propagation/joint-ab/NEXT_20261217.md) · [START A-R4](records/2026-12-04-snn-propagation/joint-ab/GOAL_AR4.md) · [OPTIMIZATION B8](records/2026-12-04-snn-propagation/joint-ab/GOAL_B8.md)。A 在冻结模型上检验相邻帧局部响应是否补回漏检，B 独立修复筛查及输入回放。独立材料仍是来源归因的前提，未放行真实平台实验。

## 上一轮开发诊断

[12 月 16 日总控复算](records/2026-12-04-snn-propagation/joint-ab/AR2_B6_REPLAY_20261216.json)覆盖 989 与嵌套 993 的 46,756 项，两条科学主判据均未通过。[N3 预检](records/2026-12-04-snn-propagation/joint-ab/N3_INIT_PREFLIGHT_20261216.json)核实 19,560 条训练媒体哈希，`scaled` 和 `continuous` 实际块内尺度分别为 2 和 1，不能直接作为匹配初始化。

**2026-12-15 · A-R1 和 B5 已结案。** [双线复核](records/2026-12-04-snn-propagation/joint-ab/REVIEW_AR1_B5_20261215.md) · [复算回执](records/2026-12-04-snn-propagation/joint-ab/AR1_B5_REPLAY_20261215.json) · [下一步](records/2026-12-04-snn-propagation/joint-ab/NEXT_20261215.md)。A `9fb9faf`、B `6fdac2a` 在两个开发面板上的 3,164 项总控复算通过。主面板 989 个祖先，993 只作嵌套敏感性。两线保留各自分支。

A-R1 v4 已补齐 993 组。双生成器训练、冻结 5% 工作点，原片→CRF 32 的实际误报 6.10%→6.12%，宏召回 39.92%→40.29%。新增漏检 1,665 片次、纠正 1,766 片次。没有触发净失效或离散额外损伤判据，结束该条件，保留误报上界的不确定性。

B4 单生成器训练、原片同域→跨域的宏召回 42.15%→18.85%，等实测 5% 后仍损失 23.59 pp。B5 指向部分共享难例，跨域两臂共同漏检 Hunyuan 74.50%、Wan 77.31%。在 SNN 同域命中后丢失的子集中，连续臂也丢失的比例为 53.43% 和 71.85%，仅 Wan 区间下界过半。没有双向一致的输入路径，暂不改积分、放电或前端。

## 历史开发参照

总控 `b9d55fd` 已复核 A `3fb6b85` 与 B `9fe0c71`。989 主集宏 AUROC：离散开/关积分 0.81537 / 0.81168，连续开/关 0.80722 / 0.81367。SNN 积分收益 +0.37 pp [-0.40, +1.14]，交互 +1.01 pp [+0.12, +1.94]，自身收益未过。完整 SNN 对无积分连续臂只高 +0.17 pp [-0.53, +0.87]。干净排名差不能证明低误报或传播优势。B 空间头比原头宏召回低 5.77 pp。993 敏感性不改变两项决定。原 996 只作历史诊断。

B `367e00d` 与云端回执一致，复算 336 个点估计全部闭合。三个固定种子在 989 上，SNN 宏 AUROC 81.46%→82.44%，5% 目标宏召回 43.48%→41.84%，实测 FPR 7.21%→6.00%；等实测 5% 宏召回只增加 0.74 pp，区间跨零。不换 399 参照。E2、E1b、CRF 38 和封存边界不变。

## 既有证据及其适用范围

- [缓存事故与修复](records/R-016-snn-robustness-plan-20261127/CACHE_FIX_P0_20261212.md)：12/11 错位缓存上的结果已撤回，不能用接近随机的旧分数判断模型。修复没有改变 P0.7 未通过的结论。
- [918 步、三种子开发结果](records/R-016-snn-robustness-plan-20261127/P08_FOLLOWUP_20261212.md)：独立 SNN 时序支路宏 AUROC **0.8127**（原 1,000 组历史口径），同样积分的连续臂 **0.8147**，统计 MLP **0.7374**。离散减连续为 −0.0020，条件 95% 区间 [−0.0083, +0.0041]。时序支路能独立判别，尚无离散优势证据。旧 N3 的 0.8177 来自融合模型，不能连成一条提升曲线。
- [采样审计](records/R-016-snn-robustness-plan-20261127/SNN_OPTIMIZATION_REVIEW_20261212.md)：八个 8 Hz 目标时刻全部精确落在原生帧上的真实视频只有 23/1,000，生成视频为 2,000/2,000。处理可能只改变真实侧；尚不能断言模型利用了这个差异。

- [训练加速](records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)：保持 FP32 与同训练语义，ATan 反向融合将同机吞吐 **66.16 → 138.83 视频/秒**，首步及 100 步回放记录差值为 0。[常规训练入口](records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)现可显式启用，FP32 8 步实测权重、梯度、膜电位、放电及预测逐项一致；原版仍为默认。

- [共同支持盘点](records/2026-12-04-snn-propagation/E2_SUPPORT_AUDIT_20261212.md)：1,000 个开发祖先没有严格匹配的原生三元组。真实/Hunyuan 有 23 组帧率及八个相对 PTS 匹配，但无原生几何匹配；真实/Wan 无同帧率配对。旧剂量低端缺口以 Hunyuan 最大，原 E2 不放行仍有效。

数据分母：AIGVDBench 本批使用 399 个训练祖先（1,197 条）、400 个独立真实校准祖先和 1,000 个开发评估祖先（3,000 条）。399 是本次训练子集的来源组数，不能当成整个数据集规模。

[修复版配对复算](records/2026-12-04-snn-propagation/E2_PAIRED_REVIEW_20261212.md)：撤回旧布局下“SNN 少降约 0.55 个百分点”的当前解释。修复后 60 组相位偏移的宏 AUROC 变化之差（SNN 减连续）为 −0.13 个百分点，祖先配对 95% 区间 [−2.06, +1.77]；仅作开发描述。

## 关键决定与依据（按时间）

[输入管线与传播准入结项](records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)：零相位差已定位为 X-CLIP 输入布局，180 条修复回归逐位一致。原 E2 物理剂量仍 18/60；独立共同网格两两和三方都未过（19/60、21/60、8/60），等剂量 0/60。现有数据不放行 CRF 38、传播机制归因或结构更改。保留 SNN 主线，先补匹配原生时基、几何及编码历史的开发配对，P0.7 与 187 个备用祖先不变。

[结项证据和云端运行路径](records/R-016-snn-robustness-plan-20261127/CLOSEOUT_20261212.md) · [记录索引](records/README.md) · [历史状态与同步快照](archive/README.md)。服务器资源以执行前实测为准，需要扩容时停下报告。

**旧 100 组含 1 个与训练精确重合的祖先，下列旧翻转与 LIF 数值只作历史记录。** [独立微扰结项](records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)：v3 独立 100 组已验收。5% 主条件下 SNN 翻转率比连续高 **2.56 pp [1.44, 3.67]**，匹配干净判决边界后 **2.11 pp [0.54, 3.75]**，方向复现但总体 3 pp 未确认。首个明显内部放大在输入 LIF 到融合；优先做固定权重的阈值裕量归因，暂不改结构。[传播材料](records/2026-12-04-snn-propagation/PROPAGATION_MATERIAL_20261212.md)仍无可放行配对，不启动 CRF 38。P0.7 与 187 个备用祖先不变。

[翻转方向复算](records/2026-12-04-snn-propagation/RGB_MICRODOSE_FLIP_REVIEW_20261212.md)：主条件 900 次判决中，SNN 新增错误 14 次、纠正 13 次；连续臂分别为 1、3 次。两臂净错误变化差 +0.33 pp [−0.89, +1.56]。[固定权重干预](records/2026-12-04-snn-propagation/OVERNIGHT_LIF_REVIEW_20261213.md)已在 12 月 13 日完成，未达到独立确认门槛。

2026-12-13：[R-016 夜间结项](records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)。14 对均完成，长训让离散和连续的干净宏 AUROC 各降约 0.8 pp；采用 918 步作下一轮开发参照。独立 200 组在 3,060 步有额外翻转 +3.79 pp [2.73, 4.86]，14/14 对同向，3 pp 界值未确认；净错误差 −0.12 pp [−1.04, +0.76]。固定权重 LIF 未达独立确认门槛，预留组封存。Hunyuan 无源片／首出绑定，实际传播仍未放行。
