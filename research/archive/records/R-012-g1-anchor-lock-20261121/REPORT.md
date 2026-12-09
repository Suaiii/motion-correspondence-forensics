# R-012 · G1：首批 24 组锚点锁定与运行锁草案

2026-11-21（Asia/Shanghai），按用户“Start G1”执行。本轮只做 CPU 读取与核验，未做任何生成、训练或模型推理。服务器产物位于 `/root/autodl-tmp/cvpr27/runs/g1_anchor_lock_20261121/`。

## 1. 结论

- **24 组锚点已锁定并完成第一审**：24 个 `eligible`，来自 24 个不同 YouTube 频道（`split_group_id = vriptch:<channel_id>`），覆盖 13 个平台类别。逐条证据见 [anchors.csv](anchors.csv)。独立复核尚未做。
- 运行锁只是草案 v0，[RUN_LOCK_DRAFT.md](RUN_LOCK_DRAFT.md) 中有三项待用户确认：P 强度、检测器骨干、δ。
- G1 剩余的阻塞项都需要用户操作：实例改为有卡模式、Hugging Face 账号授权（DINOv3 与 DF26），以及确认上述三项。
- **新的近邻工作改变了贡献边界**：VAE Rhythm / CaDet（arXiv:2611.21114，11-16）已经发表了“真实视频 + VAE 往返配对训练”，在 Seedance 2.0/2.5、Kling 3.0 等闭源生成器上测试，权重和代码都已公开。我们的 V 臂就是这个做法。论文主张因此必须落在 P 相对 V 的增量上，CaDet 是首要强基线。这一点支持 GSCL 的核心比较，但削弱了“VAE 重建训练”作为我们贡献的部分（WaveRep 已经削弱过一次）。

## 2. 选样规则（在任何检测分数产生前冻结）

脚本见 [select_anchors.py](select_anchors.py)，服务器副本 SHA256 `635a2e31…6ba0e09`，salt `G1-20261121`。输入文件 SHA 记录在 [selection_summary.json](selection_summary.json)。

| 规则 | 内容 | 本轮计数（2000 条 Vript 片段） |
|---|---|---|
| 池 | real_provenance_overlay 中的 Vript 行，要求 QC 合格且 join 正确 | 11 条未通过 |
| 范围 | 官方类别含 Film & Animation 或 Gaming 的记为 out_of_scope（不是判假） | 487 条 |
| 标签 | 上传日期早于 2022-01-01（早于可用视频生成器的时代） | 全部候选在 2009-05 至 2021-10 之间，无一被此条排除 |
| 输入 | 原生跨度 ≥ 3.0 s，分辨率 ≥ 832×480 | 90 条 + 14 条被排除 |
| 血缘 | 片段命中 A6 视觉候选对时，整个频道暂缓 | 126 条片段命中，连带 293 条同频道片段暂缓 |
| 分组与排序 | 每个频道 1 个锚点；按类别轮转，频道按 sha256(salt\|channel_id) 排序，频道内片段按 sha256(salt\|clip_id) 选取 | 435 个候选组，全部进入冻结顺序 |

**第一审增加的规则**：在看到排序结果之后、看到任何模型输出之前加入：

> 制作来源必须是相机实拍。叠加文字、台标或字幕允许保留（三臂共享），但要标注。静图或动态图形合成、绿幕合成、以 CG 为主的画面记为 out_of_scope；专业影视（可能含 VFX、作品级分组未解决）和以翻拍屏幕为主的画面记为 pending。

这条规则是在看过前 24 组画面之后才写下的，属于事后补写，在此如实说明。补抽严格按冻结顺序进行。

## 3. 逐样本结果

共抽取 29 组（排名 1–29），其中 24 组 eligible，3 组 out_of_scope（#10 图形合成、#11 舞台 CG 屏、#25 绿幕合成），2 组 pending（#17 专业电视剧、#28 翻拍屏幕）。排除率 5/29 ≈ 17%，探索 100 组时需按此预留补抽。

24 组全部通过以下检查（[media_receipts.json](media_receipts.json) 及 `media_receipts_replacements_*.json`）：

- 文件 SHA256 重算一致；
- 每帧整数 PTS 都存在且严格递增，帧间隔恒定（1001 或 512 tick）；time_base 为实测值（1/11988 至 1/30000）；
- 原生跨度 3.63 至 52.4 s；
- ffmpeg 4.4.2 完整解码 rc=0、无错误。

评审帧（中间帧，480 px）保存在 [frames/](frames)。

其他标注：
- 10 组带叠加文字或台标，已写入 reason 字段。
- 6 组（#3、#9、#13、#14、#16、#26）的源 YouTube 视频也出现在 OpenVid-HD 上游表中（按前缀精确匹配，见 [openvid_shared_source.json](openvid_shared_source.json)）。在全部 435 个排序组中，这样的源有 78 个。

ffprobe 4.4 的 frame 字段名为 `pkt_pts`。第一次运行时取的是 `pts`，导致全部判为缺失；修正后重跑，第一次的失败结果未作为证据使用。

## 4. 开发测试集与最终集（候选，未下载）

| 角色 | 候选 | 状态 | 规则 |
|---|---|---|---|
| dev_test | AIGVDBench test 划分（20 个开源 + 11 个闭源生成器，CC-BY-4.0，`AIGVDBench/AIGVDBench`）。本项目此前只拉过其扩展子集，按已暴露开发数据对待 | hf-mirror 可达，未下载 | 真实片段若其 YouTube 源 ID 属于训练侧任一来源组则剔除（OpenVid 与 Vript 存在 78 个共享源）；Wan 系生成器单列 |
| final_confirmation | DF26（10 个 2025–26 生成器，含配对真实片段，gated=auto）；Open-Seedance-2.0（CC-BY-NC）；KIVI（MiniMax H3、Seedance 2.5，仅生成片段，配 DF26 真实片段） | 本项目从未使用过；DF26 需要 HF 账号接受条款 | 12/16 冻结前只做下载、哈希和计数，不查看画面、不打分；真实片段的源独立性在下载时核查 |

这些最终集与 VAE Rhythm 论文的测试集相同，公开基准中这是可以接受的，但 CaDet 在其上的成绩是公开的。我们方法的选择不得参考这些成绩。

## 5. G1 关口状态（截止 11/27）

| 项 | 状态 |
|---|---|
| 24 组标签、血缘、原生 PTS/time_base | 完成第一审；独立复核待做 |
| 探索 100 组的冻结顺序 | 已固定：排名 30 起，按同一规则补抽 |
| 运行锁实值 | 草案 v0；P 强度、检测器骨干、δ 待用户确认 |
| dev_test / final 指定 | 候选已定；DF26 需 HF 授权；下载未开始 |
| 环境冒烟测试 | 未开始：实例当前为无卡模式；服务器缺 diffusers、timm、cv2（torch 2.8.0+cu128 可用） |

本台账取代 R-005 中只有表头的 `anchors.csv`；R-005 原文件和 SHA 保持不变。
