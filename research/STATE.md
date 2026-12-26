# 当前状态｜2026-12-26 · 伪事件写入与脉冲匹配完成开发选型

[复盘](records/2026-12-26-snn-event-match/REVIEW_20261226.md) · [按问题查证据](records/2026-12-26-snn-event-match/README.md) · [方法](records/2026-12-26-snn-event-match/METHOD.md) · [推理](records/2026-12-26-snn-event-match/inference/README.md)。云端 `snn_event_match_20261226_v1` 已结项；审查分支 `snn/event-results-20261226`，本地 `snn/event-integration-20261225`。

**保留 `D_trace_rare`，精确差分传输 E 与其同判决。** 七路 17 档计数、局部对应与历史关系、低运动真片加权的线性头。新时序没有全局语义旁路，不是旧八块主干。目标 5% 原片→CRF32，时序宏召回 47.37%→43.18%，实际误报 4.30%→4.35%；语义 81.92%→71.14%，等权融合 84.58%→75.30%，融合误报 4.95%→2.75%。原位胜错位重训，连续 F 同样受益。深层改定标和复位未过。尚无离散特异性、1% 稳定增量或真实平台证据。

**下一步建议，未启动。** 冻结 D/E、F、Z、语义及融合，换独立校准与来源格式有共同支持的新评估材料，先复验对齐与额外保持。暂不开 187 备用和终测。本批已多次开发选型；K400/Pika 各 6,000 训练，1,000 真校准，九源假 6,876、真 2,000。九源非九库，K400 与 X-CLIP 上游重合。[上批拆分](records/2026-12-26-snn-event-split/REVIEW_20261226.md) · [第一阶段](records/2026-12-04-snn-propagation/phase1/README.md)
