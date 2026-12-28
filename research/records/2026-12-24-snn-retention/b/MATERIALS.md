# B｜未暴露来源候选与缺口 · 2026-12-24 清点，12-25 交接

**保留同库 14,715 个来源键作为待查上限，已证实可用 0，停在清单。** 未匹配到既往台账不等于未暴露。这是 16,000 个候选文件名，各在 Real、HunyuanVideo、Wan2.1 有同名条目；不是 48,000 个独立样本。没有读取视频、打开项目封存、分配样本或启动复验。不改变 399/400/989/993 的任何分母。

## 1 · 候选：来源簇与角色

只用[本轮两级回执及云端清单封签](RESULTS.md)、[五份索引](../../../archive/datasets/README.md)和[已归档的外库审查](../../2026-12-21-transfer-controls/source/README.md)。按整簇追溯，以下单位不可跨行相加。候选表示有查证入口，不表示取得片源。H/W 指 HunyuanVideo / Wan2.1 **T2V**。

| 索引与版本 | 来源簇线索 | 真实侧 / 生成侧 | 排除后仍可追查的上限 |
|---|---|---|---|
| AIGVDBench `bf48acaa49` | train/val 的 11 位键；同键全部剪辑和角色合并 | Real 实拍待证 / H、W 同名，未绑定实际请求 | 14,715 键，16,000 个文件名 |
| GenVidBench `701cafb6f9` Pair1 | 20,131 个 0 标签名 → 1,746 个 Vript 暂定键 | Vript / ms、pika、t2vz、vc2 | 909 个 0 标签键，不是 H/W |
| 同版 Pair2 | 13,416 个 0 标签名 → 13,416 个 HDVG 暂定键 | HDVG / CogVideo、Mora、MuseV、SVD | 13,157 个 0 标签键，不是 H/W |
| RA-Bench `a979505a` / `5c39eda7` | 110 场景 → 81 个母片 URL 键 | 真实锚片 / 首帧 I2V，含 Wan2.2 | 若隔离 HumanProof 重合，仅 17 键、20 场景；非项目隔离结论 |
| V2V-Bench（归档论文版） | 整段参考输入，未见逐条映射 | 实拍待证 / Veo-3.1 编辑 | 41 是格式检查条数，独立键数未知 |
| SynthForensics `610aac82` | FF++ 参考源 ID | 参考真片 / Wan2.1 **I2V** | 参考图、任务和源时刻未闭合，独立键数未知 |
| UNICBench `bc436358` | Propagation 50 个目录，38 个有 `origin` | `reference` 实拍待证 / AnyV2V 编辑 | 目录不等于不同母片，独立键数未知 |

## 2 · 排除：历史暴露与近重复风险

### 同库：从文件名回到来源簇

[本地五份固定清单](../../../archive/datasets/README.md)与回执逐个验大小和 SHA。[逐层计数与输入封签](materials.json) · [重复风险分解](quarantine.json)。AIGVDBench `bf48acaa4920990af3dd2a511ea88e63354df305`，对 train/val 使用[旧划分器](../../../../research-code/snn_mast_baseline/plan_aigvdb_native_holdout.py)的大小写敏感 11 位来源键。只取三个发布包的 ZIP64 中央目录和尾记录，不读成员字节；官方直连超时后用项目既有镜像，三份目录都重现了[原目录子集的 SHA](../../R-016-snn-robustness-plan-20261127/AIGVDB_NATIVE_HOLDOUT_PLAN_20261210.json)。这是索引核对，不是完整包或媒体 SHA 验收。

| 保留到哪一步 | 来源键 | 文件名 | 排除与依据 |
|---|---:|---:|---|
| train ∪ val | 15,457 | 16,996 | 14,000+3,000 行，隔离不合命名规则的 3+1 行；12,952 与 2,951 键交 446。三个包各 16,996/16,996 同名非空成员。 |
| 排除整个官方 test | 14,983 | 16,355 | 排除 474 键、641 行；不用项目 test 分配表，不查 187 备用。包括旧 399、校准与嵌套开发来源。 |
| 合并已知历史用途 | 14,962 | 16,330 | 另排 Vript 21 键、25 行。其它可比台账未再减键；余下文件名在 OpenVidHD `87062926` 清单全部逐名命中。 |
| 再隔离提示簇 | **14,715** | **16,000** | 247 键、330 行。仅 train 11,924、仅 val 2,404、跨两者 387，须整簇处理。13,603 键仅 1 条，其余 1,112 键各 2–6 条。 |

- 五本[历史台账](../../R-016-snn-robustness-plan-20261127/AIGVDB_REAL_CALIBRATION_20261210.json)按同一命名空间合并：N3 的 9,780 个 YouTube 键（不含 Pika 等异名空间）、N2 175、H1/H3 各 24、旧校准 325。去重 10,304，排序 JSONL 摘要还原为 `ca3fd6d0b6927d0d16d52a96fc491c157a3907fe928f75dcd87615804ce656a1`。其中 N2 与 train/val 交 29、H1/H3 各交 3，均被整体 test 排除，不能再减一次。
- 另核 OpenVid 校准 1,004、旧开发 596、历史扩充真实侧 1,500、[Vript 2,000 行](../../../archive/records/R-012-g1-anchor-lock-20261121/REPORT.md)的 828 键、历史 YouTube 可比键 106、HDVG 暂定键 100。旧开发和扩充与 train/val 分别交 104、240，均在 test 排除中；Vript 的 22 个相交键只有 1 个已排。将历史候选也保守排除，不能说每条都上过模型。无稳定来源键的旧条目仍未知。
- 目录提示为**未压缩大小与 CRC32 同时相同**。train/val 内真实、H、W 分别有 2、51、55 个重复组触及候选，影响 4、227、238 键；合并 238 键，与跨键重复提示文本（合并空白、忽略大小写）命中的键集合相同。不能据此证明字节相同、任务复用或真实内容重复。另用整个官方 test 作签名排除，真实/H/W 触及 0/124/135 个候选键，合并 135；其中 126 与内部提示重叠，净再隔离 9。故扣 `238+135−126=247`，不自行挑保留片。

### 外库：不能直接补 H/W

| 来源 | 历史暴露或重复提示 | 排除边界 |
|---|---|---|
| Pair1 | 74,135 名；历史 830 键（含 Vript 828），与官方 test 交 5、与同库初筛交 6 | 三项按并集排除 837 键；四类生成片各 13,501 名，仅作其他生成器线索。 |
| Pair2 | 67,860 名；历史 181 键，与官方 test 交 22、与同库初筛交 73；旧 HDVG、CogVideo 各 100/100 成员名重合 | 并集排除 259 键。按该版 0/1 清单，不把旧称“HDVG 假片”或当前标签 0 当作实拍鉴定。两 Pair 另有 135 键交集提示。 |
| RA-Bench | 64/81 个母片键与 HumanProof 交；T0 与 Main 共用路径 | 按母片整簇处理；若已用 Main，不能把同一 T0 当新片。实发平台不等于离线 T1。 |
| V2V-Bench | 项目暴露、母片重复均未知 | 参考编辑不能代替未见 T2V；无逐条清单，暂不计数。 |
| SynthForensics | train/val 源 ID 分别与 FF++ 720/720、140/140 相同 | 若用过相应来源即整簇排除；不能按另一个文件名重计。 |
| UNICBench | `origin` 与 `reference` 的谱系、跨任务重用和项目暴露未知 | 不能把同一参考源的多次编辑计作独立来源。 |

GenVidBench 键来自各版文件名；RA 用母片 URL。异名空间的键只作重叠报警，不断言跨库同源。GenVidBench 不等于 GenVideo-N3。旧库和未覆盖的异名转载、变体、镜头重剪及跨库内容簇均未排净。

## 3 · 未知：逐条权限、首出与原生字段

各行均指**候选的原生文件**，不是旧片、作者设置或发布转码。尺寸含宽高、SAR、旋转；编码含 codec、像素格式、代际及处理历史。每行的内容近重复、独立实拍身份、首出文件 SHA 和封存盲核均未通过，不能将“未见命中”填成“无风险”。

| 来源 | 权限及谱系缺口 | 原生尺寸 | 原生帧率 | 完整 PTS / time_base | 编码及处理 |
|---|---|---|---|---|---|
| AIGVDBench Real / H / W | [旧库卡](../../R-016-snn-robustness-plan-20261127/AIGVDB_REAL_CALIBRATION_20261210.md)标 CC-BY-4.0；逐条上游权利、用途、生成任务与首出未知 | 未知 | 未知 | 未知 / 未知 | 未知 |
| Pair1 / Pair2 各角色 | 标签不证实拍，逐片来源许可、任务、生成版本及用途未知 | 未知 | 未知 | 未知 / 未知 | 未知 |
| RA-Bench | 作者标 98 个场景 cleared、12 个 conditional；7 个需署名。逐项许可、首帧哈希与首出未核 | 未知 | 未知 | 未知 / 未知 | 原生未知；T0 已统一编码 |
| V2V-Bench | 提交字节、源片授权、任务回执未知 | 未知 | 逐条未知 | 未知 / 未知 | 未知 |
| SynthForensics | 参考源时刻、许可、任务回执未知 | 未知 | 设置 16，实测未知 | 未知 / 未知 | 真/假原生代际未知 |
| UNICBench | 实拍母片、参考输入、编辑权、首出未知 | 未知 | 未知 | 未知 / 未知 | 未知 |

仅由有权方盲查封存重叠，B 不查看封存名单或媒体。[旧 989 的格式证据](../../2026-12-04-snn-propagation/mechanism-a/AR3_REVIEW_20261216.md)不能填补这些空格。原生字段逐条完整也不等于真假在这些字段上有共同支持。

## 4 · 可准入：全部为 0

| 用途（各自冻结、整簇互斥） | 已准入 | 还缺什么 |
|---|---:|---|
| 训练扩充 | 0 | 训练用途权、实拍来源及生成版本、去重签收、原生窗和输入资格；不能拿筛查片回填。 |
| 复验校准 | 0 | 缺独立实拍 400 簇及用途批准；旧 400 不可复用。 |
| 未曝光复验 | 0 | 独立真片、H、W 各缺至少 400 个合格来源簇；其他生成器另计，不能混填。 |
| 终测 | 0 | 另行授权、单独封存、触发与访问记录；本次不预分配。 |

上述是[准入合同草案](REPLICATION_CONTRACT.md)的分母下限和缺口，不是建库配额或下载指令。同名仅为来源/文本关联；T2V 不强求视频母片。**唯一建议**是另经用户手动批准后，按[单链前置检查](GOAL_PROMPT.md)核一份同库原生证据；无件、缺件或不符立即停，不递补。即使通过也不增加准入数。

## 清单复算

本次交接只需在仓库根执行 `python3 -B research-code/snn_mast_baseline/retention_b/verify_tables.py --materials`，核对已提交的回执封签、逐层扣减、簇大小和零准入。无需读取逐条身份。

**历史云端定位，非下一轮操作。** 逐键候选为 `metadata-only.jsonl.gz`（末级目录内，解压后 SHA 见 [quarantine.json](quarantine.json)），逐行保留来源键、清单分区、候选文件名和未分配标记。`c37b1d8` 初版因 JSON 键顺序未通过字节核对，名单和数值不变；`eea9106` 固定排序，三种进程哈希种子复算一致。首版现场留在云端。以下为原清点时在云端项目根的验证入口：

```sh
run=runs/snn_ab_20261213_v1/opt_b/retention_b_v1/f0678ffcdd1d157044202b0a32094844af532ec5
base=$run/materials-46a16c40db0765c9d693cf6a5e8d3a42a77d7d23
last=$run/quarantine-eea9106b7996246fa62406b16ce1225cacbba1b3
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/$base"
/root/miniconda3/bin/python -B "$base/materials.py" --verify
/root/miniconda3/bin/python -B "$last/quarantine.py" --verify
```

原始脚本：[公开目录索引](../../../../research-code/snn_mast_baseline/retention_b/public_index.py) · [历史键复算](../../../../research-code/snn_mast_baseline/retention_b/materials.py) · [风险隔离](../../../../research-code/snn_mast_baseline/retention_b/quarantine.py)。公开索引解压后 SHA 见 [materials.json](materials.json)；`--block-test` 生成的全 test 签名命中摘要见末级回执。本次不重新取目录。
