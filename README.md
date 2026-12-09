# Motion Correspondence Forensics

研究 AI 生成视频检测中的脉冲时序建模与传播鲁棒性。当前采用可观测的压缩历史作为研究主线，近期目标为 IEEE ICME 2027。

从 [研究约定](research/projects/motion-forensics/BRIEF.md)、[当前状态](research/projects/motion-forensics/STATE.md) 和 [工作计划](research-plan/WORK_PLAN.md) 开始。状态记录保留各时点的结论与更正，旧阶段计划不代表当前执行授权。

截至 2026-12-09，已再次核对本地与云服务器（66份既有文件SHA未变，检查范围内无12/04之后的新产物）：

- P2 的 24 来源、三强度共 72 项生成与探索读出已完成；P3 的 5,400 条 CaDet 评分及 P7 两套各 1,800 条指标已完成。这些是辅助开发实验。
- N3 的五臂五种子共 25 组训练已完成。最佳臂宏平均 AUROC 为 0.8177；尚未确立脉冲机制相对强匹配对照的优势。后续探针、误报与采样限制见 [12/02 判读](research/projects/motion-forensics/records/R-016-snn-robustness-plan-20261127/REVIEW_20261202.md)。
- 云端 GPU 当前空闲，无项目实验进程；数据盘 250 GiB，约余 18 GiB。以上为本次观测，不代表持续监控或计费状态。

[12/09 同步复核](research/projects/motion-forensics/records/R-018-project-cloud-sync-20261209/REPORT.md) · [12/04 同步核验与代码差异](research/projects/motion-forensics/records/R-017-project-cloud-sync-20261204/REPORT.md) · [训练结果](research/projects/motion-forensics/records/R-016-snn-robustness-plan-20261127/TRAINING_20261201.md) · [代码](research-code/) · [历史证据索引](research-plan/README.md)

完整视频、权重、特征和大规模逐样本产物以云服务器为主；仓库保存源码、协议、摘要及哈希回执。云端执行代码与本地版本不一致时保留独立快照，避免覆盖研究历史。最终封存集不作为开发数据。

GitHub 原首页的阶段汇总保留为 [历史快照](docs/project-status-20261016/README-historical-20261123.md)。

参考论文、版本与阅读笔记入口见 [references/](references/README.md)，含BibTeX和许可已核对的MAST v3 PDF。
