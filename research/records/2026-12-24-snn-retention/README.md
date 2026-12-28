# 第二阶段｜按问题取证

**2026-12-25 已完成两线首轮与 A 的逐片复核。** [先读复核与建议](audit/README.md) · [错误计数和运行回执](audit/recount.json)。原派发词留作方案追溯，不按旧任务重跑。

[A 的结果](a/README.md) · [A 的复算](a/REPRODUCE.md) · [B 的结果](b/RESULTS.md) · [B 的复核](b/REVIEW.md)。合入主线后，A 按[原配置](a/config.json)中的摘要校验 [12 月 24 日的登记原件](README.20261224.md)（`74fae9f`）。本页自 `9f70bca` 起包含后续复核。

[当前状态](../../STATE.md) · [共同口径与分线方案](PLAN.md)。仅在核数或实现时查相应行。以下是第一阶段证据，不能当作本批结果。

| 问题 | 直接证据 | 实现或输入 |
|---|---|---|
| B4 D 到底怎么出分 | [逐种子表](../2026-12-04-snn-propagation/optimization-b/B4_989_PER_SEED.csv) · [摘要复算](../2026-12-04-snn-propagation/phase1/results.json) | [时序与独立头](../../../research-code/snn_mast_baseline/train_temporal.py) · [输入和读出](../../../research-code/snn_mast_baseline/model.py) · [训练](../../../research-code/snn_mast_baseline/optimization_b/b4_train.py) |
| A：原片、CRF 32 的错误能否一一对应 | [工作点和交换计数](../2026-12-04-snn-propagation/mechanism-a/AR2_OPERATING_POINTS_20261216.csv) · [旧 LIF 干预及局限](../2026-12-04-snn-propagation/OVERNIGHT_LIF_REVIEW_20261213.md) | [云端输入、权重和索引](../2026-12-04-snn-propagation/joint-ab/ROUND_TRANSFER_20261215.json) · [读入核验](../../../research-code/snn_mast_baseline/mechanism_a/ar2_data.py) |
| B：G 相比 hard 多做了什么 | [两向配对差](../2026-12-04-snn-propagation/optimization-b/B10_PAIRED.csv) · [旧 B9 配方](../2026-12-04-snn-propagation/optimization-b/PREREGISTRATION_B9_20261221.md) | [排序](../../../research-code/snn_mast_baseline/optimization_b/b9_loss.py) · [惩罚及开关](../../../research-code/snn_mast_baseline/optimization_b/b11_loss.py) |
| 材料：先查哪批来源 | [本地清单与重叠数](../../archive/datasets/README.md) · [原划分](../R-016-snn-robustness-plan-20261127/AIGVDB_NATIVE_HOLDOUT_PLAN_20261210.md) · [格式混杂](../2026-12-04-snn-propagation/mechanism-a/AR3_REVIEW_20261216.md) | [外库审查](../2026-12-21-transfer-controls/source/README.md) · [旧严格草案](../2026-12-04-snn-propagation/optimization-b/B11_MATERIALS_20261223.md) |

## 已执行的首轮派发词

两线均从包含本页的同一版主线新建分支；不要沿用旧工作树的 HEAD。分线只写本批 `a/` 或 `b/`，实现放 `research-code/snn_mast_baseline/` 下对应的新子目录。共同模型只读。各自提交协议、实现和结果，总控更新 STATE。

**START**

> 从本地 master 读取 research/BRIEF.md、research/STATE.md 和 research/records/2026-12-24-snn-retention/PLAN.md，执行共同部分及 A。只做冻结模型的 U/P/C 配对，按全体真片和未见假片核算净收益；交付原路复现、匹配质量、替换剂量、双向差及是否值得训练。不得把原片恢复当作可部署方法。按本批 README 分支交接，提交后给出 SHA、复算入口和停点。

**OPTIMIZATION**

> 从本地 master 读取 research/BRIEF.md、research/STATE.md 和 research/records/2026-12-24-snn-retention/PLAN.md，执行共同部分、B 与材料段。只做三条件开发筛查，区分整体收益和 G 的贡献；另交未暴露来源及缺口清单，不开复验。按本批 README 分支交接，提交后给出 SHA、复算入口和停点。
