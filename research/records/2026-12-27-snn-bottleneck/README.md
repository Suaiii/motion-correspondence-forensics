# 来源、伪事件和读出｜2026-12-27

[结论与纠正](REVIEW_20261227.md) · [42 个正式模型](scores.csv) · [共同方案](PLAN.md) · [上一轮方法](../2026-12-26-snn-event-match/METHOD.md) · [旧主干与新专家共同漏检](../2026-12-26-snn-event-next/RAW_RECOVERY_20261227.md)。运行根 `runs/snn_bottleneck_20261227_v1/`。逐片数据、模型和完整日志留在服务器。

**只用 [runs_native.json](runs_native.json) 和 [result_native.json](result_native.json) 作当前主表**。`runs.json`、`result.json`、`diagnosis.json`、`transfer.json` 中 A 的 M/L 是撤回的混合预处理版本，修订表中保留为 `M_old/L_old`。B 完全一致。分会话服务中断及任务串线，总控接手云端执行；B 采用子会话的读出结构，未采用初版移位逻辑。以下为同一总控的交叉核算，无独立审核人签收。

复核 B 线请用[实际训练方案](b/EXECUTION.md)。[初版代码与修订记录](b/archive/README.md)仅供追溯。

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

## 双线记录与版本

以下目录相对于本批云端 `control/`。各运行提交、回执位置与哈希见 [清单](runs_native.json)，复核版本见下。配置在 [A](control/coverage/config.json)、[修复](control/coverage/native.json)、[B](b/config.json)。

- A：[方案](control/coverage/PLAN.md) → [准入](control/coverage/admit1_receipt.json) → [纠正](control/coverage/REPAIR.md)。`coverage1/` 中 `admit1` 对原 399 对 H/W 先按共用媒体合并到 398 单元，五处整帧和中心感知哈希、原生八帧 RGB 同时对照 23,557 条，另去 9 个内部关联单元，留 389。每次 194+194 互斥。该批属 AIGVDBench 官方 test 的历史内部 train，仅作开发。未重新引入旧开发或预留。匹配单源 `p194_v2`（执行代码 `code_p194`）；补充源经 `gpu_native2` 重提，16 条对照与库逐值相同，778 条倒序回放完全一致。正式混源 `mix2`，[12 个模型](control/coverage/mix2_receipt.json)与 `mix1` 训练 ID 和权重相同。`p199*` 不是正式分母；13 条配对缺失均为主面板外的 WildScrape。
- B：[执行协议](b/EXECUTION.md)。`input2/` 中 `gpu_motion` 首批浮点误差即停，`gpu_motion2` 复原五通道内存布局后 [motion2](b/motion2_receipt.json) 全部 34,101 条零位移误差为 0。8 帧像素回放逐值一致；另用静止与三种已知平移核内部位移和残差。`linear` 4 个 R0，E0 复用 P6；`gpu_E0`、`gpu_E1`、`gpu_S` 各 6 个 R1，固定三个种子各 1,880 步，合计 33,840 次更新。三次 GPU 任务约 170 秒，显存分配峰值 2.47 GiB，运动材料提取 964 秒；不可外推为旧八块主干的成本。
- 回放：`replay_a2` `468a568` [A](control/coverage/replay_native.json)；`gpu_replay_b` `1543d4b` [B](b/replay.json)。按原资格记录重组名单、标准化、权重与梯度，24 个线性模型从权重重新算分，最大差 2.92e−13 以内。18 个神经读出核同种子初始化、120,320 个访问次序和末态，换一套计数实现重算全部得分，误差 0。使用同一骨架和检查点，不代表从零再训可完全复现。
- 统计：`review2` `468a568`，[分层和指标复核](diagnosis_native.json) `diagnosis2`、[同源](transfer_native.json) `transfer2` 均 `5b25869`。[时间步控制](clock.json) `clock1` `ffce4c5` 只看 B，使用旧清单中未变的端点。按来源内祖先、整种子及校准 ID 做 4,000 次配对重抽。主表 `mean` 每行按召回、等误报召回、实际误报；`contrasts` 每项为点值和 95% 两端，`shift` 是转码减原片。重抽校准的点值仍用真实冻结阈值。确定性端点复制仅为配对，不增加样本数。另用直接展开样本比对六个端点的 24 次附加重抽。

```sh
D=research/records/2026-12-27-snn-bottleneck
python -B "$C/bottleneck_review.py" "$R" "$D/runs_native.json" /tmp/snn_review_replay.json
```
