# 同片输入交换｜九源检测的压缩损失从哪一路进入？

[两天联合判断：原片漏检占比、换入与换回同一次错误、SNN 研究取舍](SYNTHESIS_20261226.md)

[实验复盘与下一步](REVIEW_20261226.md) · [协议](PLAN.md) · [配置](run.json) · [上批九来源](../2026-12-25-snn-event-coding/README.md) · [源码](../../../research-code/snn_mast_baseline/event_control/)

![冻结四组合的实际工作点和召回变化](channel_swap.png)

| 要核对的问题 | 证据 |
|---|---|
| 两路各换一次会怎样 | [四格总表](summary.csv) · [配对效应及区间](effects.csv) · [逐种子、去一来源](estimates.json) |
| 错在谁、误报集中在哪 | [同片交集](overlap.json) · [分源整数](source_counts.csv) · [阈值、分数、运动层和排序](cells.json) |
| 有没有错位、算错或重训 | [推理签收](receipt.json) · [主分析](statistics.json) · [独立对账](verification.json) |

`00/10/01/11` 依次表示原片、仅换五路像素变化、仅换两路局部轨迹、两路都换为 CRF32。同一 ID 及八时刻。按各模型原校准分数标准差计算 `margin=(logit−阈值)/SD`，`tail` 为 512 条真片的第 26 大 margin。`effects.csv` 率和差均为比例，乘 100 转为百分数和百分点。`pixel_after=11−01`、`trajectory_after=11−10`。`source_counts.csv` 每行单种子；`hits` 是判假数，`low` 和 `other` 是 `kinetics400` 的划分，不能重复计入。`summary.csv` 中误报个数为 3 个种子相加；漏检等比例是按种子、九源等权的比率，均以各来源全分母计。

## 版本与复核

GitHub 分支 `snn/event-results-20261226` 为从远端 `151cd32` 建立的实验快照。集成分支 `snn/event-integration-20261225` 保留原历史。上批历史执行 SHA 指原工作树和云端代码归档；相应可共享结果和源码快照为 `4d79d69`。本轮执行 SHA 直接对应发布分支。

| 步骤 | 执行版本 | 产物 |
|---|---|---|
| v1 | `e5c8515` | 写面板计数停止，无分数，原因见 PLAN |
| 四格回放 | `984c04f` | `predictions/{seed}-{arm}.npz`、`baseline.json`、`receipt.json` |
| 主分析、独立实现、对账 | `048727f` | `cells.json`、`estimates.json`、`statistics.json`、`independent.json`、`verification.json` |
| 后验交集 | `3da2bbf` | `overlap.json`。每种子和来源分别计，`lost_and_pixel` 及 `lost_and_trajectory` 都包含 `lost_and_both`。`SD-OD` 等在共同正确子集上按 10/01/11 顺序记 `left` 仅左对、`right` 仅右对、`both`、`neither` |

上游为云端项目下 `runs/snn_event_20261225_v1`；本批 `runs/snn_swap_20261226_v2`。v2 推理用时 748.65 秒，持有 GPU 锁 727.51 秒；五个子进程退出码均为 0。日志在 `logs/`，脚本归档在 `code/<完整提交>/src/`。仓库聚合 JSON 保持原始字节；逐片分数、独立复算中间表和模型留在云端。`verification.json` 含中间表摘要。

在本页目录中，运行 `python3 -B tables.py` 核对签收，重建三张 CSV 和误差交集汇总。`python3 -B figure.py` 需 Pillow 和中文字体（非 macOS 设 `CJK_FONT`）。如需从逐片分数重算，在云端 v2 运行根使用下列 CPU 命令。脚本会校验已有结果；同名文件不一致时停止。无需再跑 `swap.py`。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py=/root/miniconda3/bin/python
src=code/048727f036721347b18a4586d7a7c3e037e75d38/src/research-code/snn_mast_baseline/event_control
"$py" -B "$src/swap_stats.py"
"$py" -B "$src/swap_independent.py" ../snn_event_20261225_v1 .
"$py" -B "$src/swap_verify.py"
"$py" -B code/3da2bbfd6efb9f05acba7fecc448a31f9c2eddc1/src/research-code/snn_mast_baseline/event_control/swap_overlap.py
```
