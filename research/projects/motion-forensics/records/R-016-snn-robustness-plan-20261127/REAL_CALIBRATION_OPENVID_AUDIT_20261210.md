# R-016 OpenVidHD 校准候选来源 ID 复核

2026-12-10，北京时间。主实例 OpenVidHD 候选仍为 `/root/autodl-tmp/cvpr27/data/video_evidence_expansion_20261008/range_subset_v1` 下已经核验过的原媒体。为加强候选来源身份复核，我将 OpenVid-1M 仓库固定版本的 `OpenVidHD.json` 官方成员索引下载到云端 `runs/r016_temporal_20261210/real_cal_openvid_manifest_v2/`，文件大小 15,284,572 bytes，SHA-256 `2292ffafc71ae6937998cd03e8d8bfab5dba1132afdf52515972bb466cd49db6`。该索引覆盖 433,523 个媒体成员。[OpenVid-1M 官方数据卡](https://huggingface.co/datasets/nkp37/OpenVid-1M)

## 结果

- OpenVidHD 候选池中 1,008 条只出现在 AIGVDBench 官方 test 划分的实拍 clip，均逐名命中固定版本的 OpenVidHD 官方成员索引。每个 11 字符来源 ID 都等于媒体文件名中的前缀，并与 AIGVDBench 官方 split/receipt 的 `source_video_id` 命名字段一致。
- 1,008 个候选有 1,008 个不同来源 ID。对照 N3 全部 38,044 行祖先 ID 和文件 SHA，ID 重合为 0、SHA 重合为 0。对照已使用的 AIGVDBench 开发 receipt 的 596 个真实祖先 ID 与对应文件 SHA，也均为 0。按 AIGVDBench 官方 split 清单，这些来源 ID 在 train、val 中均为 0，在 test 中为 1,008。
- 原候选池内部 507,528 对五帧感知筛查中的两对相似片经 19 帧复查均为高度相似，涉及的 4 个不同来源 ID 继续排除。剩余 1,004 个来源 ID 可进入单独真实校准打分。这里的校准池来自 AIGVDBench 官方 test-only 来源成员，分配后只用于阈值校准，N3 原开发评估预测保持既有分数并用于度量跨来源实际误报及召回。
- 官方索引提供精确 OpenVidHD 成员文件名，没有附上原始来源 URL 或原始源媒体 SHA。因此这轮把 ID 交叉核验和划分独立性提升到“官方成员名、官方 source ID 字段及跨清单不重叠”三项相符，仍保留该上游元数据缺口。评分采用统一 X-CLIP/N3 帧采样与 224×224 几何预处理，完整报告会显式保留 OpenVidHD 的 H.264 1080p 来源特征与 MSR-VTT 条件差异。

## 复算和状态

可复算脚本 [`audit_openvidhd_calibration_ancestors.py`](../../../../../research-code/snn_mast_baseline/audit_openvidhd_calibration_ancestors.py) 接收候选片链接、官方 OpenVidHD 文件名索引、AIGVDBench 三个官方划分、N3 清单与 AIGVDBench 开发回执，输出聚合 JSON。云端脚本、索引和逐字段聚合分别留在 `real_cal_openvid_manifest_v2/audit_openvidhd_calibration_ancestors.py`、`real_cal_openvid_manifest_v2/OpenVidHD.json`、`real_cal_openvid_manifest_v2/identity_audit.json`。轻量核验摘要见 [`机器可读回执`](real_calibration_openvid_ancestor_audit_20261210.json)。

这 1,004 条尚未提取模型特征或生成任何模型分数。当前主干单路留出门未通过，因此这批候选只能用于独立真实校准和跨来源工作点诊断，不会触发受控传播实验。
