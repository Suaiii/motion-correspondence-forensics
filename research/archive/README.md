# 归档与恢复

日常只读 [BRIEF](../BRIEF.md) 和 [STATE](../STATE.md)。第一阶段查 [结项与复算](../records/2026-12-04-snn-propagation/phase1/README.md) 或 [逐日证据索引](phase1-20261224/INDEX.md)。[数据清单](datasets/README.md) · [早期方法](methods/) · [云端回执](cloud-sync/README.md)

## 历史版本

2026-12-24 转入第二阶段。第一阶段原始主线 `40ca274`；规划后、清理前 `b3e77d5`。日常目录移出了早期运行镜像、旧任务框架、同步代码副本、过期启动器、旧分支状态与未绑定的任务书。原文件仍在 Git，云端原始数据不在这次整理范围。旧文档标记的 `提交:路径` 可直接交给 `git show`，无需切分支：

```sh
git show 40ca274:research/STATE.md
git show 40ca274:research-plan/WORK_PLAN.md
git ls-tree -r --name-only 40ca274 -- research-runs server research-runtime research-plan
git show 40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B4.md
```

查 12 月 10 日之前的旧路径用 `git show 40ca274:research/archive/layout-20261210/PATH_MAP.json`。历史实验按当时的执行提交和回执重现；绑定到不同合同的同内容回执可能有多个路径。

## 保留的早期记录

| 编号 | 内容 | 主文件 |
|---|---|---|
| R-004 | 数据有效性与短剧候选 | [报告](records/R-004-data-and-drama-20261025/REPORT.md) |
| R-006 | 元数据探针解释与纠正 | [报告](records/R-006-probe-interpretation-20261026/REPORT.md) |
| R-007 | OVPI与检测器状态 | [报告](records/R-007-ovpi-and-detector-status-20261027/REPORT.md) |
| R-008 | 检测器库存 | [报告](records/R-008-detector-inventory-20261027/REPORT.md) |
| R-009 | MAST旧版本与素材溯源 | [报告](records/R-009-mast-and-reference-provenance-20261027/REPORT.md) |
| R-010 | 生成器与制作流程覆盖 | [报告](records/R-010-generators-and-workflows-20261027/REPORT.md) |
| R-011 | 11/20状态整理 | [报告](records/R-011-consolidation-20261120/REPORT.md) |
| R-012 | 24个锚点及来源验收 | [报告](records/R-012-g1-anchor-lock-20261121/REPORT.md) |
| R-013 | SNN近邻与MAST v3 | [报告](records/R-013-snn-prior-art-20261122/REPORT.md) |
| R-014 | V/P准备与故障修复 | [报告](records/R-014-g2-prep-20261124/REPORT.md) |
| R-015 | 先导实验与转向 | [结果汇总](records/R-015-idea-pilots-20261124/PRELIM_EXPERIMENTS.md) |
