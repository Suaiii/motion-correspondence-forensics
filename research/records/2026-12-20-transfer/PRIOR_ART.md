# 哪些取证差异值得穿过脉冲编码？

2026-12-20 · 开训前定向查新与任务复核，基于 `f49f5f90`。本轮完成文献、历史实验、计算图和公开清单核对。以下为建议；无新检测成绩。

**撤回“优先押注分布感知动态阈值”的建议。** 输入统计调阈值已有直接近邻，五档离散引起双向漏检的证据仍缺。先用已有冻结特征判断：**固定学习目标、控制线性读出容量后，统计表示对未见生成器的低误报优势还在吗？** 若成立，再追踪这一优势最先在哪一对相邻表示中稳定减弱。来源审查并行。

## 最接近的工作

本轮以 `spiking adaptive threshold membrane potential distribution`、`AI-generated video detection temporal statistics / readout / shortcut / paired contrastive / compression`、`partial AUC` 和 `probe control tasks` 为检索组，定向查 arXiv、CVF、PMLR、ACL 与作者仓库，核对下列论文的摘要和相关方法或实验段落。列出的 arXiv 版本不代表已录用。不是系统综述或首创证明。[14 份 PDF 的路径、原文地址、页数和 SHA-256](PAPERS.json)；MAST v3 原件与本轮官方 PDF 逐字节相同。其余论文保留在本地 `research-runtime/cache/literature-20261220/`，不随仓库再分发。

| 要主张的想法 | 一手证据与重合范围 | 对我们的约束 |
|---|---|---|
| 用残差伪事件、通道专属积分和放电阈值检测生成视频 | [MAST v3](https://arxiv.org/pdf/2605.05895v3)，第 8、19–21 页。已对比固定与可学习的通道参数；软事件阈值和 LIF 阈值是两处参数。论文 ANN 同时改变注意力、混合等。 | 高度重合。保留 B4 连续截断对照；不能把 MAST 的完整融合结果与 B4 时序支路直接作差。 |
| 根据分布调整神经元阈值 | [BDETT](https://arxiv.org/pdf/2206.04426v4) 用膜电位和变化速率；[DS-ATGO](https://arxiv.org/pdf/2511.13050v1) 第 3–5 页直接研究按时间步用膜电位均值和标准差调阈，并改替代梯度；[TM](https://arxiv.org/pdf/2505.05375v3) 研究在线测试时调阈。 | 原建议的均值、方差部分有直接先例。原始残差与膜电位、训练与测试调节仍有差异。仅增加偏度和峰度说服力弱。若做，至少比较固定、通道可学习、均值方差调阈；固定反向规则。 |
| 调整分布来减轻脉冲化损失 | [RecDis-SNN，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Guo_RecDis-SNN_Rectifying_Membrane_Potential_Distribution_for_Directly_Training_Spiking_Neural_CVPR_2022_paper.html) 处理退化、饱和与梯度错配；[RMP-Loss，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Guo_RMP-Loss_Regularizing_Membrane_Potential_Distribution_for_Spiking_Neural_Networks_ICCV_2023_paper.html) 约束膜电位靠近二值输出。 | 有成熟参照。二值量化误差与五档编码下真假排序的损伤不是同一量；若扩展到五档须明确标为改编。 |
| 从时序统计或冻结中间特征恢复判别力 | [MTOR](https://arxiv.org/pdf/2610.06378v1) 第 4–6 页分析持续性与变异性；[V-PVP](https://arxiv.org/pdf/2607.15321v2) 在全局汇聚前读取局部速度与块间关系；[Hewitt & Liang](https://aclanthology.org/D19-1275/) 讨论探针控制任务。 | 统计和重读出都已有近邻。B6 的门前均值没有实现 V-PVP。探针下降仅说明特定读出下可读性下降，须经同张量干预和更强探针复查。 |
| 对应真假配对学习、优化低误报区 | [SAVGE / EDSC](https://arxiv.org/pdf/2611.24038v1) 第 8 页已有语义组内真假对比；[Zhu 等，ICML 2022](https://proceedings.mlr.press/v162/zhu22g.html) 优化部分 AUC；[TRACE](https://arxiv.org/pdf/2609.25775v1) 第 15 页在每个评估划分用真片分位数报告 ACC@5% FPR。 | 配对和难负例都不能单独作新意。必须比较伪配对和普通难例排序。部分 AUC、重定阈准确率、独立校准后的假片召回不可互换。 |
| 判断检测器是否依赖运动或转码捷径 | [Michels 等](https://arxiv.org/pdf/2607.00948v2) 研究 D3、ReStraV、Over-Coherence、NSG-VD 的采样与运动偏差，未直接检验 B4；[RA-Bench](https://arxiv.org/pdf/2608.14391v1) 附录 D.3 已有真假对称处理。 | 另查运动量分层和真对真变化；统一后处理无法恢复原生共同支持。 |

已有成熟组件和直接竞争方案。这一组论文中未找到同时证明“同源与格式匹配、同膜电位排除截断、五档取整造成额外跨生成器损失、干预后能在独立固定阈值下恢复召回”的现成方案。这个缺口仅是待检验的问题；若离散相对连续没有额外损害，就没有根据专为脉冲化设计补偿。

## 我们已有的证据与一个关键修正

[实验复盘](README.md)里，统计头相对 SNN 的未见召回表面多 7.24 个百分点，等误报后只多 2.76，H→W 为 −1.63、W→H 为 +7.15。统计头用了配对岭，B4 用逐样本 BCE。仅比较这两行无法区分表示、学习规则和工作点。两臂换生成器都损失约 23 个百分点，[B6 和 A-R2](../2026-12-04-snn-propagation/joint-ab/REVIEW_AR2_B6_20261216.md)未确认简单换读出或离散抗压缩的收益。

**256 维末端没有 256 个独立的线性自由度。** [实际代码](../../../research-code/snn_mast_baseline/model.py#L212)在 B4 的冻结 EMA 路径上只接收每帧门图的均值、最大值、标准差，合计 `g∈R²⁴`。冻结权重下，加权求和 `D`、EMA `E` 都是线性映射，两个投影拼接得到 `Z = [W₁ED; W₂]g + b`。中心化后理论秩至多 24；浮点噪声可能制造伪秩。若 `W₂` 满列秩，线性读出原则上可以从 Z 恢复全部 24 个统计量，但不能据此恢复门图。一开始就要求 Z 满秩 56 会使实验失效。优先考察门图压成三个统计量的边界，同时报告压缩前后的有效秩与原生维数结果。

[公开清单复算](RA_SCREEN.json)：[RA-Bench-LastMile 清单](https://github.com/Shuo-Liang-0111/RA-Bench/blob/main/metadata/ra_bench_lastmile.csv)共 9,900 行。排除辅助对照和仅链接条目，以 `norm_clip_id` 交叉真片及每个生成来源的 T0、T1，九个生成来源共同覆盖 110 个场景键。990 对并非 990 个独立真片；每错报一个场景就移动约 0.91 个百分点，母片还可能重复。仅凭这批场景不足以精细核实 0.5 个百分点的误报增量。清单无逐帧原生 PTS、分辨率及完整编码历史。未下载媒体。

## 三个 GPT-6.2-Sol 子会话与实验顺序

| 负责人 / 交付 | 先解决什么 | 什么情况下停止 |
|---|---|---|
| B · Locke：[对照方案](HEAD_B.md)、[配置草案](head_b.draft.json) | **第一个数据实验。** 复用 B6 缓存，统一读出容量，对比统计/末端 × 逐样本/同祖先配对逻辑，加入分层错配、原维度及连续臂。 | 若优势随目标或降维策略翻转，停止“统计表示优于网络”的解释。两臂同受益，转向通用目标；真配对不胜伪配对，不声称祖先对应有用。 |
| C · Laplace：[材料筛查](SOURCE_C.md) | **与 B 并行。** 先补源视频身份、首出与原生格式。RA 仅作 I2V 处理反例，V2V 另追真实母片；不得混作 H/W 原域。 | 无共同支持时仅报开发关联。匹配后优势消失，停止统计教师路线。 |
| A · Leibniz：[实验查重与机制协议](PROBE_A.md) | **B 留下双向信号后再扩展。** 先查共享软阈值、卷积前后与 GroupNorm 前后、门图汇聚；同一膜电位比较无界、连续截断、五档取整并拆复位。 | 不重跑旧 CRF 表或 B6 平均池化。若无局部额外损伤，停止改神经元；读出容量能解释差异时停止信息丢失主张。 |

下一步仍是讨论稿。执行前补齐运行器、配置、样本与预注册提交，独立复核另行安排。若仅离散臂在相同输入上破坏了跨视图稳定、可在匹配材料中复现的真假排序，才比较**对这部分排序定向补偿**与普通量化误差正则、普通排序及等量随机补偿。只改一个位置，推理不读配对标签。若两臂都受损，改共享环节。原[统计教师候选](NEXT.md)保留为条件分支。
