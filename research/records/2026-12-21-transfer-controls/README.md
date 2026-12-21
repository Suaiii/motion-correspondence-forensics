# 2026-12-21 · 统计特征的优势来自表示还是拟合方法？

[12 月 15–21 日科研复盘：换生成器、重编码和改变读出各自影响了什么？](SYNTHESIS_20261221.md)

**已结项，保留 B4 D。** 原片开发面板上，统一读出后的输入统计候选对 SNN 原头未见宏召回 **7.94% 对 18.85%**，差 −10.91 个百分点，配对 95% 区间 [−12.94, −8.88]。旧统计岭的 26.09% 可复现；换拟合规则即大幅变化。不能据此归因脉冲编码损失。

[结论、反证与决定](REVIEW.md) · [独立复核意见](INDEPENDENT.md) · [预注册](PLAN.md) · [配置](config.json) · [查新与历史查重](../2026-12-20-transfer/PRIOR_ART.md) · [下一项建议，未采用](SCALE_PROPOSAL.md)

| 研究问题 | GPT-6.2-Sol 子会话与交付 | 结果 |
|---|---|---|
| 能否区分卷积、GN、离散输出和复位？ | A · Leibniz：[探针](../../../research-code/snn_mast_baseline/transfer_probe.py)、[合成回放](PROBE_CHECK.md) | 工程通过。真实逐层实验未放行。 |
| 同样的读出能否保留输入统计优势？ | B · Locke：[拟合](../../../research-code/snn_mast_baseline/transfer_heads.py) | 56 个冻结端点，两方向共用维数均为 18。两臂均未通过表示门。 |
| 是否有合格的独立开发来源？ | C · Laplace：[公开索引核查](source/README.md)、[原始规则](source/protocol.frozen.md)、[回执](source/receipt.json) | 81 个上游键中 64 个也在 HumanProof。无严格准入。 |
| 两方向与两个工作点是否支持推进？ | D · Bohr：[评估器](../../../research-code/snn_mast_baseline/transfer_eval.py)、[主回执](result.json)、[全部工作点与交换](operating_points.csv) | 双向落后。配对目标没有稳定收益。 |
| 不用主求解器能否得到相同判断？ | E · Erdos：[独立实现](../../../research-code/snn_mast_baseline/verify_transfer_heads.py)、[独立回执](verify.json) | 20 组主预测判决分歧 0。复算通过，科学门槛未过。 |

## 复查入口

在仓库根目录执行 `python research/records/2026-12-21-transfer-controls/check_receipts.py`（Python 3.10+，标准库），向标准错误报告核对差异，标准输出为上表 CSV。CSV 的率均为百分数，`train=H/W` 指训练生成器，`macro` 为方向等权，交换数为相对同臂原头的判决片次，A 的共享头不增加独立样本量。服务器[主运行器](../../../research-code/snn_mast_baseline/run_transfer_controls.py)负责关联、验封、拟合和计分。四组本地合成测试共 25 项通过。

服务器项目下 `runs/transfer_heads_20261221_v1/`，预注册 `ff5e4825ee7f468f7892dfd42d59aa9738472baa`。首次 `30fce90` 因资格表与缓存行序不同，在拟合前停止，保留 `run01.log`。按生产端资格和顺序重建，4,597 行九字段全部吻合。[更正记录](PLAN.md)未变更划分、输入或科学判据。实际快照 `attempt02/` 对应 `b7b72cd933ae376c124845f4680e81cf1b8a0616`，日志 `run02.log`。CPU 执行，主干更新 0，未运行封存评测。服务器大产物保留原路径，以下为服务器实核 SHA-256。

| 相对路径 | SHA-256 |
|---|---|
| `attempt02/snapshot.tar.gz` | `e5776ba5df5baa86bf0b7b5c3c3234de1ee8cae2b76efaf449c8499f87066fb2` |
| `output02/preflight.json` | `a50ef9434ec17967b44de4c9cc66d4375325f639b031cf8783f5baaf2ce4572e` |
| `output02/trained.npz` | `7f9143f97a2e35bca0890e98c9758678b57a3d012a05cac968feecfe6dcc2847` |
| `output02/train_seal.json` | `e9d1456629e6d9d0337be37e9301d31799ac435bf8ffe015a7ce73e7061179f9` |
| `output02/predictions.npz` | `d0ceab2ae2ad7df59f547afe82190c68cbeca32cb4065658ae79341216bde270` |
| `output02/evaluation.json` | `afe0b4dc35f87153b1431290724805e6b129b28bb86f185bc75bd41b77c853cf` |
| `output02/result.json` | `104439a46dee5fedb0c6b608acc6cd05a12e45fa9fdcac7811806661a7c4f431` |
| `output02/verify.json` | `ed2a8557c39e5b8237e482ab04115e0fa50c75f4366cfb76e59de7005078ec07` |
