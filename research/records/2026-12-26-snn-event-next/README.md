# P0、P1｜时序专家能否独立承担检测

[结论与下一步](REVIEW_20261227.md) · [九来源漏检图](misses.png) · [分线协议](PLAN.md) · [保留的方法](../2026-12-26-snn-event-match/METHOD.md)

| 要查的问题 | 协议与实测 |
|---|---|
| 怎样和 MAST 单时序分支比 | [论文表 3](../R-016-snn-robustness-plan-20261127/sources/mast_v3_text.txt#L760) · [参照口径](reference.json) · [冻结工作点与诊断 ROC](reference_results.json) |
| 漏检有多少在转码前就存在 | [事后拆解](ERRORS.md) · [四头同片计数和 D/F 交集](misses.json) · [旧批按来源报假数](../2026-12-26-snn-event-match/sources.csv) |
| 新专家找回了多少旧主干一直漏的原片 | [SD 三种子、三种读出与连续对照的逐源交集](RAW_RECOVERY_20261227.md) |
| 哪些伪事件已经试过，为什么还要改输入 | [旧工作与时序可见性](EVENT_OVERLAP_20261227.md) · [下一批：来源、输入和读出](../2026-12-27-snn-bottleneck/PLAN.md) |
| 时序自己判假还是融合判假 | [联合计数](joint.json)，五位依次为语义、D、F、语义+D、语义+F；1 表示高于各自阈值。如 `00011` 为两个融合判假，三个单头均未过线 |
| P0 还缺什么，控运动以后是否仍有增量 | [准入及交集](p0/README.md) · [逐条件](p0/diagnostic1/points.json) · [区间](p0/diagnostic1/intervals.json) |
| P0 五个核心区间是否可重算 | [独立计算](../../../research-code/snn_mast_baseline/event_control/next_motion.py) · [25 项比对](motion_check.json) |
| 换 2,000 条真片是否仍可控 | [单独锁定的真片方案](REAL.md) · [准入](real/admission.json) · [转码](real/render.json) · [结果](real/results.json) · [独立复算](real-review/README.md) · [格式交集](real/format.json) |
| P1 竞争规则能否替换原版 | [复盘](p1/REVIEW_20261226.md) · [九格及融合](p1/rates.csv) · [逐来源](p1/summary.json) · [主控复算](score_check.json) |
| 脉冲实际去了哪里 | [分组分歧](p1/common.json) · [主控位置方案](CHECK.md) · [同片位置](positions.json) |

## 版本和复算

云端项目 `/root/autodl-tmp/cvpr27` 下 `runs/snn_event_next_20261226_v1/{p0,p1,real}`，父批为 `snn_event_20261225_v1` 和 `snn_event_match_20261226_v1`。逐片数据、完整训练权重和媒体留在云端。实际提交来自本地 `snn/event-next-20261226` 及其两个合入分支。GitHub `snn/event-next-results-20261227` 在上次审查版 `be58433` 上承接本批净变化；与本地基线 `771b9ec` 涉及本批的文件一致。回执中的执行 SHA 指原执行历史，不能用审查分支的整树归档替代当时的程序包。

| 任务 | 协议 → 实际代码与回执 |
|---|---|
| 参照与两线分工 | `1691f98` → `cf18b8d` |
| `snn/p0-independent-20261226` | `a922481` → `fe7e3be`、`b90f175`、`2b3ef58`，[执行摘要](p0/execution_seals.json)；独立区间核对 `6174397` |
| `snn/p1-firing-20261226` | `951818f` → `35e80f2`；共模 `e0abcf4` → `2348dee`；[归档](p1/REPRODUCE.md)；总控 `986123c` → `d00310e` |
| P0-R | `50ddb19` → `d793421`、`16ed351`、`751f17e`、`5eb2b8a`、`972ba81`；[格式](FORMAT.md) `8ceca8a` → `12f2daf`；独立核对 `50d9b3f`，`a965589` 统一回执字段 |
| 事后漏检和互补 | `d2c9a94` → `a965589`，五头交集 `2581732` → `e2ac866` |

在保存云端原始材料的机器上，用同版仓库及 `environment/venv/bin/python`。以下从仓库根运行，分数和原始材料只读，输出为汇总 JSON。

```sh
C=research-code/snn_mast_baseline/event_control
R=/root/autodl-tmp/cvpr27/runs
python -B "$C/next_reference.py" bundle | python -B "$C/next_reference.py" "$R"
python -B "$C/next_reference.py" bundle | python -B "$C/next_misses.py" "$R"
python -B "$C/next_reference.py" bundle | python -B "$C/next_misses.py" "$R" --joint
python -B "$C/next_reference.py" bundle | OPENBLAS_NUM_THREADS=1 python -B "$C/next_motion.py" "$R"
python -B "$C/next_audit.py" scores
python -B "$C/next_audit.py" positions
```

`commit` 在接收汇总时附加。画图只需本地 `misses.json` 和 `reference.json`，执行 `python -B "$C/next_figure.py"`，需 Matplotlib 及中文字体。格式初查曾因范围外样本的无效帧率停止，已按登记 ID 过滤后解析；区间核对初版误从清单取运动量，修正后从原片缓存按 ID 取并重新划分运动十分位。均未更改协议、分母或已有实验结果。
