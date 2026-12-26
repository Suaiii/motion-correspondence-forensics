# 事件信息拆分｜结构、帧差、局部轨迹

[科学结论与下一项建议](REVIEW_20261226.md) · [事前协议](PLAN.md) · [合同](run.json) · [总复核](verification.json) · [源码](../../../research-code/snn_mast_baseline/event_control/) · [上轮依据](../2026-12-26-snn-channel-swap/SYNTHESIS_20261226.md)

![结构输入的转码损伤和各组统计信息的互补性](event_split.png)

| 问题 | 入口 |
|---|---|
| 冻结网络受哪组影响？ | [A 约定](a/PROTOCOL.md) · [八格实际误报、召回和排序](a_summary.csv) · [效应与区间](a_effects.csv) · [各来源、种子](a_estimates.json) |
| 错误能否逐条换回？ | [进入和恢复交集](a_counts.json) · [逐模型逐来源整数](a_cells.json) |
| 统计信号能否单独泛化？ | [B 约定](b/PROTOCOL.md) · [七组合与四个差值](b_probes.csv) · [各源、语义互补](b/summary.json) · [校准敏感性](b/intervals.json) |
| 能找回哪批漏检？误报代价？ | [同片配对表](joint.csv) · [替换读出时新增和失去](bridge.json) · [分来源、种子](bridge_sources.json) · [去重视频](bridge_union.json) |
| 结果如何核对？ | [A 回放](a_receipt.json) · [A 统计](a_statistics.json) · [A 独立重建](a_independent.json) · [B 训练](b/receipt.json) · [B 独立重建](b/independent.json) · [合表签收](bridge_receipt.json) |

**读表。** 三位顺序 R、D、X。A 的 1 表示换入该组转码值，B 的 1 表示纳入该组。D 作为模型后缀时指离散。各 CSV 的率按 0–1、差按原单位，乘 100 转百分数或百分点；margin 以校准标准差为单位。`x0`、`x1` 固定原/转码轨迹，`diff` 为只换 R 减只换 D。`a_summary` 的低运动和其余真片计次数为三种子相加；`b_probes` 中差值行的 `probe_only` 是各自相对语义的独有计数之差。`joint` 中 `held` 只含未见九源，`low` 和 `other` 已包含在 `kinetics400` 内。各组统一按“报假”计正，真片的 `crf_negative` 是转码后判对的真片。`positive_pairs` 按视频 × 种子计次，`positive_videos` 数至少一个种子符合条件的不同视频，各行可重叠。`bridge` 中 `111-子集` 为两列整数 [新增、失去]。

## 版本与复算

云端项目 `runs/snn_event_split_20261226_v1`，上游 `snn_event_20261225_v1`、`snn_swap_20261226_v2`。GitHub `snn/event-results-20261226` 为本轮执行快照分支。`run.json` 的 `release` 是上轮基点；实际版本如下，完整提交及归档摘要在各回执中。

| 步骤 | 执行快照 | 核验 |
|---|---|---|
| `event_split.py` | `7e9e99a` | 9 模型 × 1,207 × 8 格共 86,904 个分数，含复用四格。18 次端点回放、36 次新组合反序组批核验最大差 0。持有 GPU 锁约 360 秒 |
| `event_probes.py` | `7b0360b` | 7 探针约 21 秒，七路参照零翻转 |
| `event_check_b.py` | `6cbf7d6` | 重建 238,707 个分数、660 个点值和 264 个区间端点 |
| `event_split_stats.py` | `f336a61` | A 主统计及 4,000 次配对重抽 |
| `event_bridge.py` | `8d6f0c5` | 样本和祖先双键匹配 1,207 条 |
| `event_check_a.py`、`event_confirm.py` | `6197b9c` | A 独立 260 点、520 区间端点最大误差 1.66e−14 以内，27 个漏检计数一致。集合复算合表 2,688 个整数 |

`6bd57e9` 的 A 独立检查因校验脚本漏定义 `identity` 在读面板时退出 1，未生成独立结果。`6197b9c` 补上字段列表，复算及最终对账均退出 0。原始分数及预设比较未变。日志保留在云端 `logs/`，实际源码在 `code/<完整提交>/src/research-code/snn_mast_baseline/event_control/`。A 的 `predictions/{seed}-{arm}.npz`、B 的 `b/scores.npz` 和 `b/models.json` 保留云端。仓库仅收录聚合数据、代码和图表。

在此目录用 `python3 -B tables.py` 校验所有聚合 JSON 的 SHA、旧四格点值和去重计数并重建四张 CSV。`python3 -B figure.py` 生成汇总图，使用 Pillow 和中文字体，非 macOS 设 `CJK_FONT`。要从逐片分数独立复核，在云端本批根目录运行以下只读脚本；不触发 GPU 或重复拟合。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python -B - <<'PY'
import sys
sys.path.insert(0,'code/6197b9cd1f9c1ce7940cae1ba74bf434c742af68/src/research-code/snn_mast_baseline/event_control')
import event_confirm as check
get = lambda f: check.read(check.OUT/(f+'.json'))
audit = get('verification')
assert audit['verified'] and all(check.sha(check.OUT/(k+'.json'))==h for k,h in audit['files'].items())
assert check.reconcile(get('a_estimates'),get('a_independent'),get('a_counts')) == audit['a']
n, distinct = check.bridge_check(get('a_cells'),get('b/summary'))
assert n==audit['joint_integers'] and distinct==get('bridge_union')
print('verified', audit['a'], n)
PY
```
