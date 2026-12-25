# B｜三条件开发筛查正式交接 · 2026-12-25

**科学判定：失败，停止当前配方；G 不记功。** 36/36 端点完成，工程检查通过，不等于科学通过。独立材料准入 **0**。不扫系数、不把连续臂结果归给 SNN、不回用开发片或启动复验。

[预注册](PROTOCOL.md) · [配置](config.json) · [逐门复盘与错误交换](REVIEW.md) · [材料与缺口](MATERIALS.md)

## 判定依据

主比较为 `hard+G−D`。已暴露 989 组，211/223/227 三种子，独立 400 真片逐模型取第 21 大，严格 `>` 判假。下表均为固定阈值未见召回差，单位 pp；先配对再等权，区间来自 4,000 次按来源组和整种子的配对重抽。993 只是嵌套检查。

| 臂 | H→W | W→H | 宏差 [95%] | 未见净命中/重复判决 |
|---|---:|---:|---:|---:|
| 离散 `i1d1` | −1.045 | +1.550 | **+0.253 [−3.657,+6.218]** | (−31+46)/5,934 |
| 连续 `i1d0` | +2.494 | +2.865 | **+2.679 [+1.382,+3.944]** | (+74+85)/5,934 |
| 离散减连续 | −3.539 | −1.314 | **−2.427 [−6.370,+3.033]** | −144/5,934 |

5,934 是 `989×3×2` 次判决，不是新增独立来源。连续臂简报约 **+2.680 pp [1.382,+3.944]**：用显示的两向值平均得 `2.6795`；[配对表](tables/paired.csv)未舍入值为 `159/5934×100 = 2.6794742163802`，直接保留三位是 `+2.679`。判定和交互均使用未舍入值。

- **整体未过。** 离散宏差不足 +2，区间下界不大于 0，只有 1/3 种子宏差为正，H→W 固定及等实测 5% 误报差分别为 −1.045、−0.708。误报下降不能抵销这五项失败。
- **G 的增量未过。** `hard+G−hard` 的 W→H 实测误报 −0.303，但 H→W 相对 D 的等误报收益从 hard 的 +1.651 降至 −0.708；相对 hard 的固定未见宏差 −0.118。不能给 G 记功。
- **不能归因 SNN。** 交互区间跨零；连续臂虽有正向宏差，W→H 误报 +0.506、已见宏差 −2.309，也不满足相同护栏。不能认定困难身份的因果作用或抗平台传播效果。

## 云端与本地对账

分支 `snn/retention-b`，总控基点 `74fae9fe4c6b6163050bc7f6287d045de54c3419`，原表归档提交 `fbcdf5958f229d1ebef30d3040673f5e7d84b60d`。云端项目根下，运行号与各阶段目录末段就是各自代码提交：

```text
runs/snn_ab_20261213_v1/opt_b/retention_b_v1/f0678ffcdd1d157044202b0a32094844af532ec5/
  analysis-9d74c36fba3458f299ed7d81ade8c232eebc230b/tables/
  materials-46a16c40db0765c9d693cf6a5e8d3a42a77d7d23/
  quarantine-eea9106b7996246fa62406b16ce1225cacbba1b3/
```

`queue-exit.json: exit_code=0`，`analysis.rc=0`，`check.rc=0`。原运行的[CPU 交叉复算](../../../../research-code/snn_mast_baseline/retention_b/recheck.py)按全局行重排；[回执](tables/receipt.json)分项合计 **11,236**：行、阈值、计数、点值和交换 2,592，种子差及去一种子 5,184，均值、区间端点及正向数 3,456，门判断 4。最大绝对误差 `1.3877787807814457e-17`，容限 `1e-12`。这是软件核对，不是独立人员科学复核。

本次只读核对云端回执、表和材料索引。表行数不含表头；两份私有清单只列**解压后**摘要，逐条身份不入库。

| 文件 | 规模 | SHA-256 |
|---|---:|---|
| [receipt.json](tables/receipt.json) | 11,236 项 | `d66e8f346f757dfa912bce4f8bada9d2180aae3b6700fe4bf06b94367884ad17` |
| [endpoints.csv](tables/endpoints.csv) | 144 | `699e78474137fcc8e426f94229336ea456ad103f92b01a8d1962ab948db8a89e` |
| [paired.csv](tables/paired.csv) | 864 | `627ba42d9a5ff8a6cc73a595af7e3d69115e4eaf20425d93062462d5d48e9d12` |
| [switches.csv](tables/switches.csv) | 144 | `a239f8bc7bc069e7a59c254a2a6e6d7c4610761d092b4456fb86e40531c3eb11` |
| [training.csv](tables/training.csv) | 36 | `4d1120609a4d3ffa0a342ce65e86495c30717d20528d9dcb596d0a90a9f66e75` |
| [input.json](tables/input.json) | 输入 | `087dccd569358401a2ed9d177c38f681bbc0b66824865fbd7daaca8262334414` |
| [cpu-test.json](tables/cpu-test.json) | 9 例 | `2bd30779eebfa1525a0e68e920c6754127b219fdb87b2a5bcfdc795d368d0db0` |
| [gpu-test.json](tables/gpu-test.json) | 9 例 | `6a6da69b8707c1aff6814f83bcfb2e3e29343833f4366da28b6c0f52b1003157` |
| [materials.json](materials.json) | 隔离前 | `badbd90f1a6f0d2d8c3fdb7bb321977b68398fee1c456014a780e5a1f1638ba5` |
| `unassigned.jsonl.gz` | 14,962 键 | `8bb82ef18b9e6afd57e032d0aa7e00b4551552ce5dc3ec2d8563de1e80132b6d` |
| [quarantine.json](quarantine.json) | 隔离后 | `efaffe1ac1c58e6d3b1dc1d7ace09151496778fd55c44dcc08e59efadb5c12ab` |
| `metadata-only.jsonl.gz` | 14,715 键 | `e7c0c3b204eef989c1a11cf5879b3bb6b808b700d835d753f70d10744a691e92` |

## 本地复算与停点

仓库根运行[紧凑表核验](../../../../research-code/snn_mast_baseline/retention_b/verify_tables.py)：

```sh
python3 -B research-code/snn_mast_baseline/retention_b/verify_tables.py
```

先锁云端统计和隔离回执的摘要，再沿链核对表、代码、配置和材料计数，复算配对点差、交换、去种子和门判断。期望 `Screen: False G credit: False`、`Admitted: 0`。区间仅核验封签及顺序，不凭汇总表重建逐片重抽。本次未重跑模型、校准或开发面板；下一步仅限材料准备。
