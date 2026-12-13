# 当前工作计划 · 2026-12-13 双线执行，已采用

目标是提出面向社媒传播的 SNN 视频伪造检测方法，近期投稿目标为 IEEE ICME 2027。研究约束见 [BRIEF](../research/BRIEF.md)，进展与证据见 [STATE](../research/STATE.md)。

[12 月 4 日起的项目进程](../research/records/2026-12-04-snn-propagation/README.md) · [下一项实验的方案](../research/records/2026-12-04-snn-propagation/PLAN.md)

## 12 月 4 日批次 · 12 月 13 日起并行推进

**2026-12-13 更新：B3 已完成，扩集未过；B4 待用户手动启动。** [B3 总控复核](../research/records/2026-12-04-snn-propagation/joint-ab/B3_REVIEW_CONTROL_20261213.md) · [B4 手动任务书](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B4.md) · [B4 参数](../research/records/2026-12-04-snn-propagation/joint-ab/B4_CONTRACT.json) · [A-R1](../research/records/2026-12-04-snn-propagation/joint-ab/GOAL_AR1.md)。A-R1 按原协议独立继续。B4 只做训练留一生成器的迁移与重采样对照，旧 A4 微扰暂停，沿用公共锁和分支权限。

1. A-R1 冻结四臂，先验 12 组，再按 989/993 测同片 H.264 处理引起的误报和召回损失。
2. B3 停止扩集。B4 只用原 399 组，Hunyuan 与 Wan 分别单独训练并交叉测试；同批比较原始与混合重采样训练，14 种子、两个匹配臂。主看原始视图的跨生成器低误报召回，不能推断原生格式因果。
3. 共用单卡按模型释放锁，CPU 准备并行；不自动派发，需要扩容即停。
4. 同片开发诊断与严格同母片归因分开。E2 未过，不启 E1b、CRF 38 或真实上传。

**并行工程任务：训练加速。** E2 起分段记录整轮耗时；另用 GPU 空档定位反向热点并短测一个优化。已通过[同机吞吐和数值复验](../research/records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)。[常规入口](../research/records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)已通过 8 步等价复验，可显式启用候选和切回原版；默认仍是原版，本轮不启动长训。详见[计划中的训练加速验收](../research/records/2026-12-04-snn-propagation/PLAN.md#工程任务缩短实验周转与训练时间)。

[完整方案与停止条件](../research/records/2026-12-04-snn-propagation/PLAN.md)是开跑依据。保留 SNN 方法主线；本轮仅评估时序预训练可行性。旧排期与讨论稿不触发训练。

2026-12-12 执行决定：[输入管线结项](../research/records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)已验收零相位修复，但独立共同网格物理偏移与等剂量均未放行。不在现有材料上启动 E1b 或扩大 E2，优先补可核验的匹配开发配对。

2026-12-12 决定：[独立 RGB 微扰复验](../research/records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)支持优先查输入 LIF 阈值裕量到融合层的误差传播，尚不支持直接改模型。真实传播保持未准入，待补一类可追溯原生配对。

2026-12-13 已采用：[夜间复验](../research/records/2026-12-04-snn-propagation/OVERNIGHT_CLOSEOUT_20261213.md)后保留 918 步作开发参照，不扩大长训；固定权重 LIF 确认组继续封存，实际传播等待可追溯的同源材料。
