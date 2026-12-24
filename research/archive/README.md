# 历史材料索引

这里保存早期方向、已完成的准备工作、通用框架和迁移证据。归档只是移出日常入口，不代表实验无效或文件被删除。

[云端同步历史](cloud-sync/README.md)收录 12/04 和 12/09 的原始回执、代码快照和哈希。旧 STATE 引用的两个同步目录已原名移至此处。

## 早期记录

| 编号 | 内容 | 主文件 |
|---|---|---|
| R-001 | 仓库与上下文接入 | [记录](records/R-001-context-intake-20261018.md) |
| R-002 | 旧计划清理与归档 | [记录](records/R-002-context-reset-20261018.md) |
| R-003 | 旧56370服务器快照 | [记录](records/R-003-workspace-56370-20261025.md) |
| R-004 | 数据有效性与短剧候选 | [报告](records/R-004-data-and-drama-20261025/REPORT.md) |
| R-005 | 300锚点审查草案 | [审查](records/R-005-anchor-audit-20261026/REVIEW.md) |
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

## 状态与框架

- [第一阶段状态](phase1-20261224/STATE.md) · [工作计划](phase1-20261224/WORK_PLAN.md) · [逐日索引](phase1-20261224/INDEX.md)：截至 2026-12-24 的 `40ca274`，相对链接按归档位置调整。仅用于追溯。
- [截至12/09的完整旧STATE](STATE-through-20261209.md)：迁移前原文，字节不变；其中旧相对链接需按[路径映射](layout-20261210/PATH_MAP.json)定位。当前事实请读 [STATE](../STATE.md)。
- [framework/](framework/)：上游研究合作框架、模板和多项目生成器。仅作来源参考，不是当前项目的日常入口。
- [框架来源](framework/UPSTREAM.md)；[沟通约定原文](framework/docs/COMMUNICATION.md)。

## 迁移与复核

2026-12-10将 `research/projects/motion-forensics/` 扁平化。当前记录保留在 `research/records/`，R-001～R-015进入本目录。更改Markdown导航，不改实验数字、CSV/JSON回执或运行源码。历史哈希依然指向原字节；有链接调整的Markdown原文保存在 [ORIGINAL_MARKDOWN.json](layout-20261210/ORIGINAL_MARKDOWN.json)，迁移路径和前后哈希在 [PATH_MAP.json](layout-20261210/PATH_MAP.json)。已有未提交的12/09修订在迁移前另有完整本机备份。

这次归档没有把服务器的运行目录一起改名。旧服务器路径、输入清单和哈希中的旧仓库路径按当时实验版本解释，不能用新的导航路径倒改历史回执。
