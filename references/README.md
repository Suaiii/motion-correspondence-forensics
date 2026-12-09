# 参考论文与阅读入口

更新：2026-12-09。整理项目已有引用与审读记录，不表示本轮重新完成全文查新。当前主线为SNN与传播鲁棒性；旧方向按用途标注。

## 核心阅读顺序

MAST v3 → 退化先验稿件 → TRACE → VAE Rhythm/CaDet → GenVideo。先明确方法、对照、指标及数据协议。

| 论文原文 | 项目用途 | 已有记录 |
|---|---|---|
| [MAST: Spiking Neural Networks for AI-Generated Video Detection via Temporal Residuals](https://arxiv.org/abs/2605.05895v3) | 直接方法起点；固定v3，不混用早期成绩 | [记录](../research/projects/motion-forensics/records/R-013-snn-prior-art-20261122/REPORT.md) |
| [TRACE: Trajectory Representation and Consistency Estimation for AI-Generated Video Detection](https://arxiv.org/abs/2609.25775) | 生成模型响应与低误报评测 | [记录](../research/projects/motion-forensics/records/R-016-snn-robustness-plan-20261127/EVALUATION_GATE_20261201.md) |
| [VAE Rhythm / CaDet](https://arxiv.org/abs/2611.21114v1) | 公开强基线；使用项目简称 | [记录](../research/projects/motion-forensics/records/R-015-idea-pilots-20261124/P0_AUDIT.md) |
| [DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchmark](https://arxiv.org/abs/2405.19707) | 当前数据与跨生成器协议 | [记录](../research/projects/motion-forensics/records/R-016-snn-robustness-plan-20261127/genvideo_20261201/README.md) |
| [GenVidBench](https://arxiv.org/abs/2501.11340) | 与GenVideo不同的另一个基准 | [记录](../research/projects/motion-forensics/records/R-009-mast-and-reference-provenance-20261027/REPORT.md) |
| [Your One-Stop Solution for AI-Generated Video Detection](https://arxiv.org/abs/2601.11035) | AIGVDBench多生成器数据候选 | [记录](../research/projects/motion-forensics/records/R-004-data-and-drama-20261025/REPORT.md) |
| [WaveRep](https://arxiv.org/abs/2506.16802v2) | VAE重建训练近邻；历史方向对照 | [记录](../research/projects/motion-forensics/records/R-007-ovpi-and-detector-status-20261027/REPORT.md) |
| [G2VD: Generalizable AI-Generated Video Detection via Counterfactual Intervention and Causal Disentanglement](https://arxiv.org/abs/2607.04607) | 反事实干预近邻；未完成本地公平复现 | [记录](../research/projects/motion-forensics/records/R-008-detector-inventory-20261027/REPORT.md) |
| [Flow of Truth: Proactive Temporal Forensics for Image-to-Video Generation](https://arxiv.org/abs/2604.15003v1) | 参考素材溯源历史候选；主动模板前提 | [记录](../research/projects/motion-forensics/records/R-009-mast-and-reference-provenance-20261027/REPORT.md) |
| [SpikePose](https://arxiv.org/abs/2611.06594v1) | 运动对齐记忆近邻 | [记录](../research/projects/motion-forensics/records/R-013-snn-prior-art-20261122/REPORT.md) |

- [Beyond Clean Pixels](https://doi.org/10.1109/DLCV69906.2026.11635568)：用户前作，传播退化协议。旧记录写全文缺失，本轮已发现本机PDF；只确认文件存在，未重新阅读。
- [Real Data Lies作者仓库](https://github.com/Umbreller-F/Real-Data-Lies)：质量混杂对照，未在本项目完成公平复现。
- 退化先验驱动的多模态抗压缩虚假视频检测方法：已有[本地稿件审读记录](../research/projects/motion-forensics/records/R-013-snn-prior-art-20261122/REPORT.md)。原稿公开发布与分发许可未核实，本次不上传原稿。

## 全文与许可

[MAST v3 PDF](papers/MAST_2605.05895v3.pdf)，作者：Minsuk Jang、Yujin Yang、Hee-Seon Kim、Minseok Son、Younghun Kim、Changick Kim（2026）。2026-12-09核对原文版本页面许可为[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。按本机已有PDF原样复制，未改写。来源、版本、大小与SHA见[SOURCES.json](papers/SOURCES.json)。

原作者保留作品权利，仓库代码许可不替代论文许可。其他全文本轮未核实再分发条件，先保留原文链接。阅读笔记已在records中，不另复制一套。

## 引用

[references.bib](references.bib)包含11项最小引用条目，部分标题沿用项目简称；不猜作者、会议或页码。投稿前应从出版方导出完整元数据。
