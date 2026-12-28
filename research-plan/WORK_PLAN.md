# 已采用的工作顺序｜2026-12-28

[研究目标](../research/BRIEF.md) · [当前状态](../research/STATE.md) · [第二阶段协议](../research/records/2026-12-25-snn-event-coding/PLAN.md)

1. **共用材料。** B 先做原片八帧、多来源清单及验收缓存，处理片另交。A、C 同期实现和验证，原片验收后开训。
2. **同批比较。** A 比原映射、静态保强度和含历史的写入，分开控制输入和后八块。全连续和稠密 ANN 作系统参照。总控只开一条 GPU 训练队列。
3. **一次评完。** C 同时报原片、同片转码、格式效应、语义与等权融合、实际误报和各来源漏检。总控独立核查，不据中途结果更改参赛格。新来源、平台和终测另行冻结。

4. **定位同片损失。** [九源开发](../research/records/2026-12-25-snn-event-coding/REVIEW_20261225.md)后停 T、留 S，冻结 OD/SD/SF 做[同片四组合交换](../research/records/2026-12-26-snn-channel-swap/REVIEW_20261226.md)，核对像素和轨迹的分数、召回、误报及同片漏检交集。
5. **拆分事件信息。** [结构、帧差、局部轨迹](../research/records/2026-12-26-snn-event-split/PLAN.md)：A 测冻结检测器对各组的敏感性，B 测七种统计组合的独立判别力，总控检查同片交集、低运动误报与对照。
6. **匹配写入与放电。** [原主干对照](../research/records/2026-12-26-snn-event-match/PLAN.md)拆开结构量和分母，逐通道定标及复位均未替代 SD。[开发选型](../research/records/2026-12-26-snn-event-match/README.md)保留多级计数和格点关系，核对差分收发、低运动误报、语义增量与匹配连续对照。冻结候选，停止在这一面板搜索。

7. **复验材料与局部竞争。** [P0/P1 并行](../research/records/2026-12-26-snn-event-next/PLAN.md)各执行一次。P0 未达到独立双类准入，另锁定[真片误报](../research/records/2026-12-26-snn-event-next/REAL.md)；P1 保留独立写入、停止该竞争规则。总控复算同片漏检、语义互补和连续对照。[复盘](../research/records/2026-12-26-snn-event-next/REVIEW_20261227.md)

8. **分辨训练来源、输入和读出。** [A/B 并行](../research/records/2026-12-27-snn-bottleneck/PLAN.md)：A 固定检测器，比等量不同来源；B 从原生帧提取运动对齐事件，交叉读出。收窄第 6 步的停止范围至同缓存的重复改写，保留原方案作锚点。已完成[统一预处理补跑和复核](../research/records/2026-12-27-snn-bottleneck/REVIEW_20261227.md)，停止本轮替换；以 `mix2` 为准。

9. **检验历史运动的预测和判别增量。** [三折真片预测](../research/records/2026-12-27-snn-innovation/PLAN.md)通过后，冻结七路分数，训练离散和连续偏差头；复核转码漏检、重拟合、简单差分与整图错位。[复盘](../research/records/2026-12-27-snn-innovation/REVIEW_20261227.md)：保留局部预测偏差研究，不替换原专家，不增加 SNN 深度。

10. **同输入训练脉冲与连续专家（计划已定，新训练未开）。** [旧六份权重只读回放](../research/records/2026-12-28-snn-adaptive/AUDIT.md)完成。[新方案](../research/records/2026-12-28-snn-adaptive/PLAN.md)用同一份七路变化和六路预测偏差，比同构八块网络；两侧均对照学习和固定神经元参数。先判独立时序增量，再决定是否做七路归因和融合。片内动态阈值暂缓。

[第一阶段](../research/records/2026-12-04-snn-propagation/phase1/README.md) · [旧计划取回方式](../research/archive/README.md)
