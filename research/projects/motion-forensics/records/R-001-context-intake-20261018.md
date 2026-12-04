# R-001 · 仓库下载、背景核查与沟通系统接入

核查时间：2026-10-18T20:51:03+08:00。

## 问题与本轮实际行动

用户要求下载研究仓库、理解其研究背景，并从 research-partnership 为本会话建立沟通系统。两个仓库均完整 Git clone；研究仓库通过 HTTPS，框架通过现有 SSH 身份克隆。本轮阅读文档、检查代码/产物结构、解析结果 JSON 并校验归档哈希，没有复跑研究实验。

研究源：[Suaiii/motion-correspondence-forensics](https://github.com/Suaiii/motion-correspondence-forensics)，提交 `b4a7f8f16f47e2606371e9bd581fcd400a27657f`。
框架源：[Suaiii/research-partnership](https://github.com/Suaiii/research-partnership)，提交 `84c75465214a4195a62262e4f5758a0254b8ecb1`。

## 背景地图

| 位置 | 用途与当前认识 |
|---|---|
| `research-plan/WORK_PLAN.md`、`task-hermes/project.json` | 正式旧计划与 DAG，当前快照停在 9/22；任务数 116，与冲刺草案引用的较新主工作区不同 |
| `research-plan/CCFA_SPRINT_PLAN_V2_20261016.md` | 待 D0/D4 决定的 GSCL 主线、阶段门与退路，已于 10/17 合并 |
| `DEVLOG.md`、`server/` | 10/16 前服务器代码、manifest 和紧凑结果快照；是有日期的归档，不是实时远程状态 |
| `research-runtime/`、`research-code/`、`experiments/` | 旧局部对应/算子研究、采样与原型、诊断和训练代码；多数旧入口带 Windows 路径 |
| `research-runs/` | 有版本与范围的历史研究证据，包含负结果 |
| `server/cvpr27-server/` | 可迁移执行底座：catalog、数据/祖先审计、采样/特征、训练/评测、预算与冻结；README 的待办需与较新产物交叉核实 |
| `experiments/meta_shortcut_probe_20261016/` | 捷径诊断报告、脚本与结果；四项记录哈希均一致 |

## 观察、解释和推荐

观察：研究不是从 9/22 停止；10/16 的 AL145 与 D3 v3 产物可见。AL145 正式门未通过；全假 Sora 队列无法定义 AUROC。元数据三池可分且真实来源可分，支持混杂风险需要控制。

解释：不能由元数据探针直接推断具体像素模型依赖捷径。R0 的编码—解码操作不隔离解码器，去噪强度也不隔离单一阶段。GSCL 可作为有价值的操作性比较，机制因果主张仍需额外对照。上述是本轮推理，不是新实验结论。

推荐：先用最近邻精读与干预定义决定试点是否值得做，再处理 D0/D4。10/16 草案引用的论文状态、新颖性、官方截止和资源估计未在本轮重新外部核验。

## 接入决定

采用上游 README 建议的嵌入方式：将跟踪文件复制至研究仓库 `research/`，排除 `.git`；用原脚本创建 `projects/motion-forensics/`，填写 BRIEF、STATE 和本记录。研究根 AGENTS 和外层工作区 AGENTS 均链接恢复入口。项目状态只维护在嵌入目录，独立框架克隆保持干净。

日常沟通遵循上游原则：明确推荐、竞争解释、证据和可区分解释的行动；仅维护最低必要记录，阶段结束更新 STATE。没有创建自动化或额外会话。

## 下载基线证据哈希

以下 SHA-256 从上述 Git 提交读取，绑定下载基线；AGENTS 的本地接入改动不影响其基线哈希。探针四项与其 REPORT 一致，AL145 与 DEVLOG 的 `7dc21233` 前缀一致。哈希一致不等同于重新执行或独立科学复核。

| 基线文件 | SHA-256 |
|---|---|
| [`AGENTS.md`](../../../../AGENTS.md) | `39c0a9f94265246725c29aa13c369d53fe030834c78f9766bc805cee24e613c1` |
| [`research-plan/WORK_PLAN.md`](../../../../research-plan/WORK_PLAN.md) | `27f784d59c02d25319b7ae024715b873abe1a122c2d2160709734c05f17d0310` |
| [`research-plan/task-hermes/project.json`](../../../../research-plan/task-hermes/project.json) | `e4d612669f7ed28690fe75d5d12d97b4069cd930577d976d962d62736d31671b` |
| [`DEVLOG.md`](../../../../DEVLOG.md) | `5312c0b42f5ed30f3418f438590cd01e15df7ce1a39b607f7e51faa675619569` |
| [`research-plan/CCFA_SPRINT_PLAN_V2_20261016.md`](../../../../research-plan/CCFA_SPRINT_PLAN_V2_20261016.md) | `3228bb5d697f9746f8c1a90acaa38693282b60fce50778929ac54ea54c9bbbd2` |
| [`experiments/meta_shortcut_probe_20261016/REPORT.md`](../../../../experiments/meta_shortcut_probe_20261016/REPORT.md) | `2365640a7dc191e9d68ed29a9f6e304c3fc839debc006ec075a176dc8531df7e` |
| [`experiments/meta_shortcut_probe_20261016/probe.py`](../../../../experiments/meta_shortcut_probe_20261016/probe.py) | `eff8b0139509f600c248c2f9fb10574c0fc4d0859ddca3f9750ab1ab0309af82` |
| [`experiments/meta_shortcut_probe_20261016/real_vs_real.py`](../../../../experiments/meta_shortcut_probe_20261016/real_vs_real.py) | `4546b1bc923693e94f411f267e37f1b223a186946c46c7c7fe53403b87a9b408` |
| [`experiments/meta_shortcut_probe_20261016/out/results.json`](../../../../experiments/meta_shortcut_probe_20261016/out/results.json) | `346058f7bd6955af8d3ed96a75fdec214b119065ed5d56408da867d5aa94abec` |
| [`experiments/meta_shortcut_probe_20261016/out/real_vs_real.json`](../../../../experiments/meta_shortcut_probe_20261016/out/real_vs_real.json) | `377f85578ee4d4a2ed6b42c3d5d0af4efa11ebdc7cc74fc0281cd56471218cf0` |
| [`server/runs/video_evidence_v1_prep/AL145_dense_baseline_quality_excluded_retry2_20261016/results.json`](../../../../server/runs/video_evidence_v1_prep/AL145_dense_baseline_quality_excluded_retry2_20261016/results.json) | `7dc21233dc4414c88fffd24aba90a0e61948fecb4ea59acfb07b46b4617d2dc3` |

## 验证与交接

检查新建 Markdown 的本地链接可解析、模板占位符已清除、框架原文件除声明的 AGENTS 定制外与上游一致、既有 WORK_PLAN/project.json/实验代码及证据与下载提交一致、无嵌套 `.git`。具体统计见本轮工具检查输出。

本轮没有服务器运行句柄；下一会话从 BRIEF → STATE → 相关证据恢复。剩余研究决定 D0–D4 保留待定，接入工作本身已完成。
