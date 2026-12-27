# 来源、伪事件和读出｜2026-12-27

[共同方案](PLAN.md) · [上一轮方法](../2026-12-26-snn-event-match/METHOD.md) · [旧主干与新专家共同漏检](../2026-12-26-snn-event-next/RAW_RECOVERY_20261227.md)。运行根 `runs/snn_bottleneck_20261227_v1/`。逐片数据、模型和完整日志留在服务器。

## 共用参照复训

总控从 [balance1](../2026-12-26-snn-event-match/balance1/receipt.json) 封存的两份缓存独立重建离散 D 与连续 F 的 1,288 维读出；未调用原训练代码。比对来源、类别、划分、祖先、源摘要、原生采样时间和缓存顺序。只用 6,000 真、6,000 假原片拟合，低运动训练真片 600 条，参数拟合后才和旧权重、分数比较。两头各 11 次更新；原片 23,557 行、转码 10,544 行各两头共 68,202 个分数，最大绝对误差 1.41e−12。此处包括非主面板记录，不能把核对行数当作样本量，亦不能证明原始视频到缓存的提取正确。CPU 用时 82.21 秒。

- 方案 `6fa6837`，独立复训 `e8acfa5`，[程序](../../../research-code/snn_mast_baseline/event_control/bottleneck_refit.py)与[回执](refit.json)；云端 `control/refit1/{refit.py,run.log,receipt.json}`。复算从仓库根执行，`R` 是服务器 `runs` 目录，输出指定不存在的新文件：

```sh
C=research-code/snn_mast_baseline/event_control
R=/root/autodl-tmp/cvpr27/runs
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B "$C/bottleneck_refit.py" "$R" /tmp/snn_bottleneck_refit_reproduction.json
```

## 为什么继续改输入

对[正负像素发放](../2026-12-26-snn-event-match/POLARITY.md)等旧模型做事后交集。每个模型各自使用 1,000 条原片真片第 51 高分为阈值，严格大于才判假。只选当代 D 与 F 在原片、转码**四次都判真**的开发片。表内每种旧方法都要求同片在原片和转码两次均判假。以下为按片数，数对为 **假片检出 / 真片误报**。

| 限定范围 | 分母：假 / 真 | 正负 D_only | 合并极性 A_only | 正负连续 F_only | D_only 与 F_only 共同 |
|---|---:|---:|---:|---:|---:|
| 全体共同阴性 | 2,462 / 1,848 | 244 / 66 | 214 / 67 | 233 / 57 | 187 / 43 |
| 其中运动最低档 | 280 / 169 | 147 / 49 | 153 / 55 | 126 / 35 | 115 / 32 |
| 其余九档 | 2,182 / 1,679 | 97 / 17 | 61 / 12 | 107 / 22 | 72 / 11 |

正负事件能触及旧专家看不到的片，但其中很多也能用连续量触及，且最低运动档集中了 49/66 个额外误报。D_only 与 A_only 的读出维数也不同。不能把 244 当作新检测器的净收益，不能用这组样本调阈值。运动档由训练真片十分位定义；最低档在全部开发真片中有 200 条，在此条件下保留 169 条。

[复算程序](../../../research-code/snn_mast_baseline/event_control/bottleneck_audit.py)读取已冻结的 `balance1`、`polarity1`、`factor1` 分数和 `p0/inventory1` 运动记录，先核 10 个端点 × 两个视图 × 九假一真共 200 个计数及校准阈值。[结果](overlap.json)中的 `D_not_A` 要求 D_only 两次均阳性、A_only 两次均阴性，`D_and_F` 指两种像素极性头都两次阳性。执行：

```sh
python -B "$C/bottleneck_audit.py" bundle | python -B "$C/bottleneck_audit.py" "$R"
```
