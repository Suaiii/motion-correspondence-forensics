# 当前研究状态 · 2026-12-12

**独立浮点微扰复验完成：SNN 在 5% 工作点更常翻转，未确认净错误增加。真实传播仍未放行。** 近期目标为 IEEE ICME 2027。主问题是：在采样条件可比时，离散放电能否比匹配的连续模型更好地抵抗社媒传播退化？

[12 月 4 日起的项目进程](records/2026-12-04-snn-propagation/README.md) · [下一项实验的方案](records/2026-12-04-snn-propagation/PLAN.md)

## 可以沿用的证据

- [缓存事故与修复](records/R-016-snn-robustness-plan-20261127/CACHE_FIX_P0_20261212.md)：12/11 错位缓存上的结果已撤回，不能用接近随机的旧分数判断模型。修复没有改变 P0.7 未通过的结论。
- [918 步、三种子开发结果](records/R-016-snn-robustness-plan-20261127/P08_FOLLOWUP_20261212.md)：独立 SNN 时序支路宏 AUROC **0.8127**，同样积分的连续臂 **0.8147**，统计 MLP **0.7374**。离散减连续为 −0.0020，条件 95% 区间 [−0.0083, +0.0041]。时序支路能独立判别，尚无离散优势证据。旧 N3 的 0.8177 来自融合模型，不能连成一条提升曲线。
- [采样审计](records/R-016-snn-robustness-plan-20261127/SNN_OPTIMIZATION_REVIEW_20261212.md)：八个 8 Hz 目标时刻全部精确落在原生帧上的真实视频只有 23/1,000，生成视频为 2,000/2,000。处理可能只改变真实侧；尚不能断言模型利用了这个差异。

- [训练加速](records/2026-12-04-snn-propagation/TRAIN_SPEED_20261212.md)：保持 FP32 与同训练语义，ATan 反向融合将同机吞吐 **66.16 → 138.83 视频/秒**，首步及 100 步回放记录差值为 0。[常规训练入口](records/2026-12-04-snn-propagation/TRAIN_ENTRY_20261212.md)现可显式启用，FP32 8 步实测权重、梯度、膜电位、放电及预测逐项一致；原版仍为默认。

- [共同支持盘点](records/2026-12-04-snn-propagation/E2_SUPPORT_AUDIT_20261212.md)：1,000 个开发祖先没有严格匹配的原生三元组。真实/Hunyuan 有 23 组帧率及八个相对 PTS 匹配，但无原生几何匹配；真实/Wan 无同帧率配对。旧剂量低端缺口以 Hunyuan 最大，原 E2 不放行仍有效。

数据分母：AIGVDBench 本批使用 399 个训练祖先（1,197 条）、400 个独立真实校准祖先和 1,000 个开发评估祖先（3,000 条）。399 是本次训练子集的来源组数，不能当成整个数据集规模。

[修复版配对复算](records/2026-12-04-snn-propagation/E2_PAIRED_REVIEW_20261212.md)：撤回旧布局下“SNN 少降约 0.55 个百分点”的当前解释。修复后 60 组相位偏移的宏 AUROC 变化之差（SNN 减连续）为 −0.13 个百分点，祖先配对 95% 区间 [−2.06, +1.77]；仅作开发描述。

## 下一项决定

[输入管线与传播准入结项](records/2026-12-04-snn-propagation/E2_FOLLOWUP_CLOSEOUT_20261212.md)：零相位差已定位为 X-CLIP 输入布局，180 条修复回归逐位一致。原 E2 物理剂量仍 18/60；独立共同网格两两和三方都未过（19/60、21/60、8/60），等剂量 0/60。现有数据不放行 CRF 38、传播机制归因或结构更改。保留 SNN 主线，先补匹配原生时基、几何及编码历史的开发配对，P0.7 与 187 个备用祖先不变。

[结项证据和云端运行路径](records/R-016-snn-robustness-plan-20261127/CLOSEOUT_20261212.md) · [记录索引](records/README.md) · [历史状态与同步快照](archive/README.md)。服务器资源以执行前实测为准，需要扩容时停下报告。

[独立微扰结项](records/2026-12-04-snn-propagation/RGB_MICRODOSE_V3_REVIEW_20261212.md)：v3 独立 100 组已验收。5% 主条件下 SNN 翻转率比连续高 **2.56 pp [1.44, 3.67]**，匹配干净判决边界后 **2.11 pp [0.54, 3.75]**，方向复现但总体 3 pp 未确认。首个明显内部放大在输入 LIF 到融合；优先做固定权重的阈值裕量归因，暂不改结构。[传播材料](records/2026-12-04-snn-propagation/PROPAGATION_MATERIAL_20261212.md)仍无可放行配对，不启动 CRF 38。P0.7 与 187 个备用祖先不变。

[翻转方向复算](records/2026-12-04-snn-propagation/RGB_MICRODOSE_FLIP_REVIEW_20261212.md)：主条件 900 次判决中，SNN 新增错误 14 次、纠正 13 次；连续臂分别为 1、3 次。两臂净错误变化差 +0.33 pp [−0.89, +1.56]。优先用固定权重拆分放电输出与复位的作用，见[供手动发起的 Goal](records/2026-12-04-snn-propagation/NEXT_GOAL_LIF_20261212.md)，尚未执行。

2026-12-13：已按[夜间协议](records/2026-12-04-snn-propagation/OVERNIGHT_GOAL_20261212.md)开跑两臂开发长训。经[GPU 预检](records/2026-12-04-snn-propagation/OVERNIGHT_TRAIN_PREFLIGHT_20261213.json)，Triton 与原路的 8 步权重、分数、损失逐项一致；第 4 步落盘、退出并恢复后与未中断结果一致。200 组新种子复验及条件放行的 200 组 LIF 复验已[独立锁定](records/2026-12-04-snn-propagation/OVERNIGHT_COHORT_RECEIPT_20261213.json)。[单条 Hunyuan 来源链](records/2026-12-04-snn-propagation/OVERNIGHT_SOURCE_REVIEW_20261213.md)核验完成：找到提示关联及归档成员，未找到源视频输入和首出绑定，仍不准入。[14 对训练](records/2026-12-04-snn-propagation/OVERNIGHT_FULL_TRAINING_AUDIT_20261213.json)已正常退出；28 个终点、56 个检查点以及[干净集指标全量复算](records/2026-12-04-snn-propagation/OVERNIGHT_FULL_CLEAN_AUDIT_20261213.json)均通过工程验收。长训比较、独立队列剂量和 LIF 结论仍待各自验收。
