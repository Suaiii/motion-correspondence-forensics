# 伪事件写入与脉冲匹配｜2026-12-26

**当前选择：`D_trace_rare` 时序专家，`E` 是其判决完全相同的差分传输。** 使用固定多级脉冲编码和训练出的关系分类头。完整检测器另加独立语义头，两路标准化等权融合。已完成开发选型；没有证明原八块 SNN 主干或离散机制优于连续对照。

[复盘与结论](REVIEW_20261226.md) · [一张图](evidence.png) · [原视频到判决](METHOD.md) · [直接推理和权重](inference/README.md) · [上一批](../2026-12-26-snn-event-split/README.md)

| 想查什么 | 方案 | 证据 |
|---|---|---|
| 哪路输入最怕压缩，改原主干有没有用 | [主计划](PLAN.md) · [配置](run.json) | [结构混合](structure.json) · [12 次新训练](deep/receipt.json) · [配对效应](deep/estimates.json) |
| 逐级写入和计数怎么定 | [发放](BANK.md) · [定标](BANK2.md) · [参照与归一化](BANK3.md) · [微步](BANK4.md) | [五档复算](bank1/check.json) · [17 档复算](bank4/check.json) · [总数与相位](bank4/summary.json) |
| 能否从早期放电读出信号 | [截取](TAP.md) · [配对](PAIRED.md) · [二层](RELAY.md) | [解码](tap1/decoder.json) · [系统参照](pair1/averages.json) · [二层结果](relay1/averages.json) |
| 像素正负、脉冲先后与可学习写入 | [增减](CHANGE.md) · [极性](POLARITY.md) · [顺序](TRACE.md) · [神经元](LEARN.md) | [极性核查](polarity1/check.json) · [顺序对照](trace1/estimates.json) · [重拟合](learn1/averages.json) |
| 时序是否补语义，如何控制误报 | [融合](FUSION.md) · [六条件](STRESS.md) · [代价](BALANCE.md) · [事后组合](ROBUST.md) | [原融合判据](fusion1/receipt.json) · [新融合差值](robust1/fusion.json) · [同片交集](robust1/errors.json) · [六条件](robust1/panel.json) |
| 为什么读局部关系、保留几档 | [精度×余量](FACTOR.md) · [错位重训](ALIGN.md) · [强度槽](COINCIDENCE.md) | [精度区间](factor1/estimates.json) · [对齐区间](align1/estimates.json) · [两目标检查](coincidence1/receipt.json) |
| 能否只发脉冲 | [预测差分](PREDICT.md) · [收发脚本](../../../research-code/snn_mast_baseline/event_control/match_stream.py) | [单位数及消息数](predict1/usage.json) · [逐点一致性](inference/stream.json) |
| 哪些结果能重算 | [本地复核](RECHECK.md) · [复算器](../../../research-code/snn_mast_baseline/event_control/match_recheck.py) | [19 个对照](recheck1/checks.json) · [补充 1%](recheck1/low.json) · [摘要](recheck1/receipt.json) |

## 直接查表

- [工作点](operating_points.csv)：原片与同片 CRF32，`recall` 为未见九源宏召回，`fpr` 为真片误报，`low/other` 按运动组，`eq` 是等 5% 误报诊断，`auc` 是宏 AUROC。默认原片校准目标 5%，`recall1/fpr1` 为目标 1%。`seen/mixed/no_sora` 单列已见、混合和去 Sora。`model_count` 表示参与平均的模型数，确定性参照只算一次。`series=fusion` 中除 semantic 外均为融合分数；`coincidence` 需看 `mix_` 前缀。
- [配对差值](paired_effects.csv)：左项减右项，`crf32_minus_clean` 进一步扣掉原片差异。`fixed` 固定实际阈值，`recal` 重抽校准。单位为百分点，原始 JSON 为比例；1% 融合补项另见 [low.json](recheck1/low.json)。
- [逐来源表](sources.csv)：所有 `flag` 都指判为疑似生成；真片上即误报。`matched_n` 是算交集时的同片分母；原片 WildScrape 比配对分母多 13。不能把各来源新增条数直接换成宏召回增量。

## 复现入口

仓库根执行。前两行只读紧凑证据并重建表格、图片；第二行需要 Matplotlib 和中文字体，可用 `--font` 指定。第三行在能读取原有运行目录的环境中以 NumPy 重建关键指标，只输出汇总。归档路径及数据摘要均固定。重算器使用该版缓存的存储顺序，对其它版本拒绝执行。

```bash
python -B research-code/snn_mast_baseline/event_control/match_report.py
python -B research-code/snn_mast_baseline/event_control/match_figure.py
python -B research-code/snn_mast_baseline/event_control/match_recheck.py --runs /root/autodl-tmp/cvpr27/runs
```

云端运行目录在 `/root/autodl-tmp/cvpr27/runs/` 下，本批 `snn_event_match_20261226_v1`，材料与父模型 `snn_event_20261225_v1`。逐片分数、模型末轮和大缓存留云端。各批次的 `receipt.json` 给出执行版本和摘要。训练及评估分别为 [match_run.py](../../../research-code/snn_mast_baseline/event_control/match_run.py) 与 [match_evaluate.py](../../../research-code/snn_mast_baseline/event_control/match_evaluate.py)，主要读出拟合为 [match_balance.py](../../../research-code/snn_mast_baseline/event_control/match_balance.py)。
