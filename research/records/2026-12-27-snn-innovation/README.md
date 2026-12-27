# 历史结构预测与伪事件｜2026-12-27

[判断和数字](REVIEW_20261227.md) · [协议](PLAN.md) · [配置](config.json) · [主表](scores.csv) · [逐来源与低误报图](readout.png)。本地分支 `snn/event-next-20261226`。协议 `355c24b`；第一步已过，第二步未达替换条件，事后对照不选型。未增加语义头或改动原检测器。

代码目录 [event_control](../../../research-code/snn_mast_baseline/event_control)，云端 `$runs` 为 `/root/autodl-tmp/cvpr27/runs`。父目录 `$run` 为 `$runs/snn_bottleneck_20261227_v1/control/innovation1`。每个子目录保留部署源码、配置、`commit.txt` 和 `run.log`，大文件仅在云端。

| 目录 · 提交 | 运行入口及脚本参数（按顺序） | 证据 |
|---|---|---|
| `gpu_forecast` · `c64616d` | `past_forecast.py $runs config.json` | [forecast.json](forecast.json) 即 `receipt.json`；27 个网络、`weights.json`、`errors.npz` |
| `gpu_events` · `6a5f006` | `past_events.py $runs config.json release.json` | [第一步放行](release.json) · [events.json](events.json) 即 `receipt.json`；18 份分视图格点统计、27 个增量或独立头，权重和 logits |
| `eval` · `8accca2` | `past_review.py $runs config.json release.json events.json` | [result.json](result.json) · [58 行](scores.csv)；各指标以比例保存，区间为点值、下、上界 |
| `replay` · `66d1d9f` | `past_replay.py $runs config.json diagnostic.json` | [replay.json](replay.json)；不使用主评测类，另算已保存权重、阈值、召回、误报与真假两两比较 AUROC |
| `gpu_controls` · `80dadaf` | `past_controls.py $runs config.json diagnostic.json release.json` | [事后协议](DIAGNOSTIC.md) `04f1b05` · [配置](diagnostic.json) · [controls.json](controls.json)；另 5 头 |
| `plot` · `43204c2` | `past_readout.py $runs` | [只读说明](READOUT.md) `e2039c2` · [readout.json](readout.json)；额外需 `config.json, diagnostic.json, controls.json, result.json` |

已核对配置、源码和回执摘要。训练三阶段云端脚本各耗时约 50、61、42 秒，复用冻结特征，不含首次解码、X-CLIP 或运动提取。预测器输入为 log1p 后的五路历史像素和三路补充；S 循环移位的是 log 尺度的差额。D 为 17 档计数加半步余量，F 为有界连续映射，六个新事件通道读出 348 维。`D+D_M_17` 表示原 D 加离散 M、预测器种子 17；`solo` 不加原分数。`D_P6`/`F_P6` 是[修复批次](../2026-12-27-snn-bottleneck/README.md)全量单源参照。原 1,000 条校准只用真片；转码清单缺的 13 条 WildScrape 均不在九源面板。

回放 920,727 个新分数，最大差 3.20×10⁻¹⁴；58 行各 16 个指标最大差 2.22×10⁻¹⁶。重组历史后 M 的每片每时每通道 MSE 完全一致；另用 NumPy 抽查两视图、三种子、三折各前 12 条的离散/连续读出，最大差 <7×10⁻¹⁵。后缀干预是对预测器的缓存输入做的；像素缓存来自[上轮提取](../2026-12-27-snn-bottleneck/b/EXECUTION.md)，本轮未重解码。两条旧复核会话返回无关批次，未采信；以上是总控的第二实现，不等于独立人员审查。未接触独立预留、187、真实平台或终测。

云端只读重算：在项目根运行，临时目录只写聚合文件。`replay` 读取保存的特征、权重和分数，不启动训练。

```bash
runs=/root/autodl-tmp/cvpr27/runs
run=$runs/snn_bottleneck_20261227_v1/control/innovation1
out=$(mktemp -d)
cd "$out"
cp "$run/replay/commit.txt" .
/root/autodl-tmp/cvpr27/environment/venv/bin/python -B "$run/replay/past_replay.py" "$runs" "$run/replay/config.json" "$run/replay/diagnostic.json"
sha256sum replay.json "$run/replay/replay.json"
```
