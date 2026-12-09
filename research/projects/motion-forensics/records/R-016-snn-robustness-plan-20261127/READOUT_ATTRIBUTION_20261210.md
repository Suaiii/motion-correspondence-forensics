# R-016 MAST 式末端读出与块内变换对照

2026-12-10，北京时间。使用 `pairs_v1/cache/dense.pt`，沿用 N2 开发祖先划分与相同的 8 个独立源帧输入。四个积分 × 离散臂独立监督，种子 17，微批量 8、累积 8、10 轮。保持读出投影和分类头容量，按下表改动。

| 试验 | 末端读出 | 块内设置 |
|---|---|---|
| ema | 原 EMA 与按位置的门统计 | 原 N3 |
| positions | 原按位置的门统计，标量投影改用未做 EMA 的序列 | 原 N3 |
| unordered | 两路投影前分别沿时间排序，宽度与位置版相同 | 原 N3 |
| unordered_scaled | 同 unordered | 所有臂的块内预激活 ×2 |
| unordered_bypass | 同 unordered | 去掉注意力和 MLP 残差变换，保留两层原 LayerNorm |

`ema − positions` 对准共享末端 EMA，`positions − unordered` 检查显式位置和排序读出的差异。兼容两路投影宽度的排序读出丢失门统计的跨维同时性，因此后一差异也包含这部分信息变化。`unordered_scaled − unordered` 检查块活动尺度，`unordered − unordered_bypass` 检查残差变换对判别及四臂差异的贡献。这里保留原 N3 输入 LIF 的输出相关复位，离散化可改变后续状态。解耦复位的单点机制实验见 [原生帧配对](TEMPORAL_CONTROLS_20261210.md)。

云端根目录 `/root/autodl-tmp/cvpr27/runs/r016_temporal_20261210/readout_v1`。训练入口 `launch.sh` 等待配对缓存回执后，在原共享 GPU 锁下运行。每组命令为：

```bash
/root/miniconda3/bin/python train_temporal.py <dense.pt> <trial> \
    --epochs 10 --seed 17 --device cuda --scale <1 或 2> \
    --readout <ema|positions|unordered> [--bypass-transform] \
    --arms i0d0 i0d1 i1d0 i1d1
```

`compare.sh` 待四臂预测齐全后调用 `compare_readouts.py <trial目录> <paired_metrics.json>`。同一批评估祖先配对重采样 1,000 次，种子 69017，报告宏 AUROC、积分主效应、离散主效应和差中差，并逐项比较读出与变换对效应的影响。继续沿用 0.01 的最小有意义宏 AUROC 效应。整组为单种子开发诊断。

已通过原模型默认输出逐项一致、无序无状态臂的置换不变性（固定前端置零的第一个位置）、旁路分支零活动，以及合成已知结果上的配对聚合。三个运行源文件哈希在云端 `source.sha256`。训练与结论待配对缓存和云端输出。

## 语义融合掩盖对照

从同一密集缓存单独训练一个冻结 X-CLIP 语义头，种子 17、10 轮。使用同一真实校准组标准化各路分数，将所有时序臂分别与这一个语义头等权融合。复算 `ema`、`unordered`、`unordered_scaled` 的四臂独立和融合 AUROC、积分和离散主效应、交互效应，以及融合相对独立出分的同祖先配对差。35 个校准祖先用于尺度标准化。该开发对照不读正式低误报工作点。

云端 `fusion_masking_v1/launch.sh` 等待读出预测齐备，调用 `train_temporal.py <dense.pt> <seed17> --device cpu --seed 17 --epochs 10 --arms semantic`，再运行 `measure_fusion_masking.py <readout_v1> <semantic.jsonl> <metrics.json>`。默认 1,000 次同祖先抽样，种子 69017。合成同序分数的融合排名、因子与融合差值均通过预期检查。结果待读出队列完成。

## 原 N3 联合训练四臂的配对参照

从归档逐条预测复算原 N3 五种子（17、29、43、59、71）的四臂生成来源宏 AUROC。20 份预测的评估身份逐一对齐，17,484 个开发祖先共同重采样 1,000 次，种子 40617。积分主效应为 +0.00532 [0.00490, 0.00576]，离散主效应为 +0.00319 [0.00257, 0.00379]，差中差为 +0.00441 [0.00392, 0.00496]。区间条件于这五次训练，三个平均效应的区间均落在预定的 ±0.01 内。离散与交互逐种子变号，交互范围 −0.00623 至 +0.01449。这里的对照包含共有末端 EMA、原始融合和输出相关复位，且用已暴露的数据。用于给新版机制对照定参照，不能替代新版四臂验证。

云端 `archived_factorial_v1/paired.json`，复算命令为 `paired_head_auc.py <N3 归档目录> <paired.json> --archived-factorial --seeds 17 29 43 59 71`。见 [聚合指标、逐种子结果及预测哈希](archived_n3_factorial_20261210.json)。

## 完整 MAST 式四臂测时与采样交叉验证

密集缓存的原 EMA 四臂已完成。种子 17，每臂 50 次更新，按 i0d0/i0d1/i1d0/i1d1 顺序，训练时间为 23.74/48.78/23.32/49.20 秒，合计 145.04 秒，折合约 12.09 分钟/千次更新。宏 AUROC 为 .5910/.6253/.5727/.5780。样本为 315 条训练、105 条开发评估，35 个评估祖先。该数用于排程和描述，读出因子配对区间待其余试验。以相同数据和四臂组合计，五组读出约需 12 分钟训练时间，以实测为准。这个估计未计入等待 GPU、评分或汇总。云端回执见 readout_v1/ema 下各臂 JSON 和 readout_v1/ema_metrics.json。

在相同祖先、种子和预算下补做原 EMA 及无序读出的四臂稀疏重训。两种采样各自权重也交叉评分，以区分固定权重输入变化与匹配重训的效应。整批缓存的身份与重复步验证通过后，云端 native_mast_v2/launch.sh 运行归档 readout_v1/train_temporal.py，参数为 10 轮、种子 17、尺度 1，同四臂；随后调用 compare_native_readout.py <配对缓存> <密集权重目录> <稀疏权重目录> <输出>。配对 AUROC 和三项因子效应使用同一批祖先重采样 1,000 次。合成同祖先对通过交叉评分、权重哈希、匹配训练差值和分母测试。该实验保留原 N3 的输出相关复位，结果与解耦复位的单点机制试验合读。

## 共享 EMA 首个配对读数

密集开发输入、种子 17，同读出分支宽度。原 EMA 相对保留位置但移除 EMA 的变化为积分主效应 −.0010 [−.0155, .0120]、离散主效应 −.0063 [−.0235, .0088]、交互 +.0078 [−.0176, .0388]。三个区间均跨零、也均未全部落入 ±.01。35 个祖先的这一轮不能确定 EMA 的贡献是否可忽略。无序读出、尺度、旁路与稀疏重训结果待回执。云端 readout_v1/ema_positions_paired.json，以 compare_readouts.summarize 选取 ema 和 positions，祖先配对重采样 1,000 次。见 [首种子配对区间](paired_seed17_306_and_ema_20261210.json)。

## 原 EMA 的密集与稀疏交叉评分

种子 17，每臂 50 次更新，35 个留出祖先、105 条评估。原 EMA 架构匹配重训后，密集减稀疏的宏 AUROC 点估计在四臂均为负（−.0992 至 −.0461），四个配对区间均跨零。积分、离散和交互增量分别为 −.0318 [−.1153, .0692]、+.0212 [−.0894, .1237]、+.0269 [−.0915, .1474]。这里没有复现单点机制模型中匹配密集四臂的正向点估计。固定密集权重时，改用密集输入相对稀疏输入的离散主效应差为 −.0504 [−.1000, −.0053]。该差异也包含测试输入分布变化，匹配重训结果给出不同方向且区间宽。当前不能把原 N3 小效应归因于采样稀疏。

云端 native_mast_v2/ema_paired/ 下核验了 16 份预测及两套缓存哈希，对照配置与 1,000 次祖先抽样见 [聚合回执](mast_ema_native_pairs_20261210.json)。无序读出的匹配重训待回执。

在原 EMA 的 35 个真实开发祖先中，原生网格最大滞后与密集训练、密集评估的四臂 logits 的 Spearman 相关为 .036 至 .189，全部 16 个训练与测试采样组合为 .015 至 .287。同一批真实样本只有 1 条精确对齐，滞后共五档。这是类内观察性检查，不能排除模型利用由采样偏差引起的非线性或跨类视觉线索。仅靠原始 PTS 的跨类 AUROC .9857 仍作为来源混杂证据。独立确认需要匹配原生采样条件或控制采样相位。

复算入口为 check_sampling_score_association.py <native_cohort_v1/result/windows.jsonl> <native_mast_v2/ema_paired>，云端 sampling_score_v1/summary.json。逐预测哈希与 [原 EMA 配对回执](mast_ema_native_pairs_20261210.json) 一致，见 [类内相关聚合](sampling_score_association_20261210.json)。

## 显式位置与无序读出

同一密集缓存、种子 17、每臂 50 次更新。位置版减无序版的积分、离散、交互主读数分别为 −.0047 [−.0261, .0192]、−.0047 [−.0329, .0174]、−.0216 [−.0751, .0298]。三项均跨零，区间未完全落入 ±.01。无序读出逐维排序，也会改变门统计的跨维对应关系。这批 35 个开发祖先不足以区分位置效应与近似等效。配对聚合在云端 readout_v1/position_unordered_paired.json；使用 compare_readouts.summarize 选取 positions 和 unordered，1,000 次祖先配对抽样。见 [聚合与预测哈希](position_unordered_20261210.json)。
