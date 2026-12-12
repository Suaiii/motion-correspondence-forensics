# 传播验证现有材料盘点 · 2026-12-12

已登记。原 1,000 组零严格匹配直接沿用。根据云端开发目录的只读发现，优先复核 [材料配置](PROPAGATION_MATERIAL_CONFIG_20261212.json)中的候选：ComGen 的历史样本带参考键，做不看模型分数的文件哈希、实际原生 FPS/有理 PTS、1 秒物理窗口、几何和运动诊断；只有显式原真片映射、可据回执核验的编码历史与来源/划分隔离都成立才能入组，共享提示或参考键本身不够。VideoEvidence / N3 只复算开发清单和已存来源字段，清单中的标称验证或 hard-test 材料不作新开发，也不打开其媒体；仅按清单分别核查各生成器是否有原片绑定。VAE/部分去噪的 24 锚点继续仅作流程对照。运行 `r016_propagation_material_20261212_v1`，候选明细留云端。对未通过者报告各门槛分母与缺口；不下载、不扩大样本、不做模型评分。

## 已核验的库存和最小补料

[机器回执](PROPAGATION_MATERIAL_RESULTS_20261212.json)，代码 `925f878`，云端 `/root/autodl-tmp/cvpr27/runs/r016_propagation_material_20261212_v1/audit/`。其中 `candidate_detail.jsonl` 是可重新定位的云端候选表（媒体路径、哈希、FPS、time base、有理 PTS、几何、实际 ≥1 秒窗口及运动代理）。所有候选均在模型盲态；无备用或终测媒体读取。

| 池或生成器 | 清单规模与排除步骤 | 可放行 |
|---|---|---:|
| AIGVDBench Hunyuan / Wan | 沿用 1,000 祖先；真实–Hunyuan 有 23 个同帧率、八个相对 PTS 相同，但加入几何后 0；真实–Wan 同原生帧率 0；三方严格匹配 0 | 0 |
| ComGen Sora、VEO3 | 7 真 + 7 Sora + 7 VEO3，实际 21/21 文件哈希及 ≥1 秒单调原生 PTS 可用。真实 FPS 15–30（另有分数率），Sora 30，VEO3 24；共享 reference/prompt key 与真实侧实际均无交集，每个生成器 7 → 0，有理 PTS 与几何的配对漏斗因此为 0。祖先状态均未知 | 0 |
| VideoEvidence OpenSora、T2V-Zero、OpenAI-Sora | 可见的开发 train/val 为 1,778、1,808、14 个生成资产，另有 3,600 个真资产；原配对字段全 `random_pair`、未核验祖先。明确源绑定后 0，不以格式匹配替代。封存/外部条目只作清单用途统计 | 0 |
| GenVideo / Kinetics / Pika | K400 和 Pika 各 9,780 为训练行；没有绑定或独立 K400 验证清单。MSR-VTT 9,900 开发 + 100 校准；十种生成器合计 8,484 开发，均无原片绑定；旧原生抽查 MSR-VTT 0/24 满足八个独立 PTS | 0 |
| CogVideo、HDVG、历史 profile | CogVideo 已恢复 100 假片，全标祖先未知且未放行；HDVG v2 的 100 条祖先均未核验且未放行；30 个 CC0 真片与 100 个 MS 历史 profile 不具原片–生成映射。24 锚点的 48 个原 O/V 条目是流程对照，不能替代整段生成 | 0 |

ComGen 的原生灰度相邻帧 MAE 代理范围真 / Sora / VEO3 为 0.18–16.50 / 0.83–5.80 / 0.13–2.45（0–255，随 FPS 和缩放变化），即使分布范围交叠也不能抵消绑定缺失。现有库存没有可审计的整段生成配对。

**最小补料优先做一个生成器。** Hunyuan：优先找绑定真实母片和其首出 24 Hz/原生 960×544 的生成版本；现有 23 组仅供追溯真实拍摄母版或生成导出日志，若几何只能靠事后转码得到则不纳入严格比较。Wan：需要原生 16 Hz/832×480 的已绑定真实母片，或从可控采集/生成端以同合同重新收集；现有 24–30 Hz 真片无对应。每对保留祖先 ID、两文件 SHA、原始导出版本及 codec/pixel format/SAR/rotation、原生有理 PTS、相同 ≥1 秒窗口及运动强度层。先在独立开发候选上核对这些字段和祖先隔离，再登记并冻结；当前不购买资源或追加数据。

### 补查已有 Luma / Pika / Vidu 导出清单

等待确认实验期间，另核对云端 `data/video_evidence_expansion_20261008/range_subset_v1/operational` 的 `catalog.jsonl`、`upstream_origin_audit.json` 和 `receipt.json`。在已有质检计数内，从候选真片和每个生成器中核查 source ID 有无以及可连接数量；不重新解码，不用文件名匹配当作来源证明，不挪用此前划为独立真实校准的 OpenVidHD。登记[复算脚本](../../../research-code/snn_mast_baseline/audit_propagation_export_links.py)及运行目录 `r016_propagation_export_links_20261212_v1`。若生成侧绑定为零，则仍缺生成输入和首出记录，即使视频文件已有也不放行。

补查完成：[独立机器回执](PROPAGATION_EXPORT_LINKS_RESULTS_20261212.json)，代码 `188d7b7`，云端 `runs/r016_propagation_export_links_20261212_v1/summary.json`。真片候选 1,500（1,499 过已有质检）；Luma、Pika、Vidu 各 500，均过已有媒体质检，但每种的生成侧 source ID 是 **0/500**，显式绑定同一真片为 **0/500**。旧审计还记录 202 个实拍文件名前缀可能出现于上游训练、56 个可能出现于验证，不能以片级 split 代替祖先隔离。此档案可以列入补料候选库，不能释放为传播对照；优先补能把生成批次、源视频哈希和导出链连接起来的记录，而不是再下载一批同名文件。
