# 同片输入交换｜九源检测的压缩损失从哪一路进入？

[协议](PLAN.md) · [配置](run.json) · [上批九来源](../2026-12-25-snn-event-coding/README.md) · [源码](../../../research-code/snn_mast_baseline/event_control/)

![冻结四组合的实际工作点和召回变化](channel_swap.png)

| 要核对的问题 | 证据 |
|---|---|
| 两路各换一次会怎样 | [四格总表](summary.csv) · [配对效应及区间](effects.csv) · [逐种子、去一来源](estimates.json) |
| 错在谁、误报集中在哪 | [分源整数](source_counts.csv) · [阈值、分数、运动层和排序](cells.json) |
| 有没有错位、算错或重训 | [推理签收](receipt.json) · [主分析](statistics.json) · [独立对账](verification.json) |

`00/10/01/11` 依次表示原片、仅换五路像素变化、仅换两路局部轨迹、两路都换为 CRF32。同一 ID 及八时刻。按各模型原校准分数标准差计算 `margin=(logit−阈值)/SD`，`tail` 为 512 条真片的第 26 大 margin。`effects.csv` 率和差均为比例，乘 100 转为百分数和百分点。`pixel_after=11−01`、`trajectory_after=11−10`。`source_counts.csv` 每行单种子；`hits` 是判假数，`low` 和 `other` 是 `kinetics400` 的划分，不能重复计入。`summary.csv` 中误报个数为 3 个种子相加；漏检等比例是按种子、九源等权的比率，均以各来源全分母计。
