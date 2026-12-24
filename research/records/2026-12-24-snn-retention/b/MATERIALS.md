# B｜未暴露来源候选与缺口 · 2026-12-24

**保留同库 14,715 个来源键作为待查上限，已证实可用 0，停在清单。** 未匹配到既往台账不等于未暴露。这是 16,000 个候选文件名，各在 Real、HunyuanVideo、Wan2.1 有同名条目；不是 48,000 个独立样本。没有读取视频、打开项目封存、分配样本或启动复验。不改变 399/400/989/993 的任何分母。

## 同库：从文件名回到来源簇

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

## 外库：不能直接补 H/W

| 固定证据 | 可见量与排重 | 不能放行的原因 |
|---|---|---|
| GenVidBench `701cafb6f9` Pair1 | 74,135 名；0 标签 Vript 20,131 条 → 1,746 个暂定键；历史键提示 830（含上述 828），扣历史、test 和同库候选交集后上限 909 | 1 标签为 ms/pika/t2vz/vc2 各 13,501；不是 H/W。无新增逐片实拍、许可及原生字段核验。 |
| 同版 Pair2 | 67,860 名；0 标签 HDVG 13,416 条 → 13,416 暂定键；历史提示 181，同法上限 13,157；旧 HDVG、CogVideo 各 100/100 成员名重合 | 1 标签为 CogVideo/Mora/MuseV/SVD。按此版 0/1 清单，不照抄旧库存中“HDVG 假片”的称呼，也不把 0 当实拍证明。两 Pair 互有 135 个键提示，不能相加。 |
| [旧跨库审查](../../2026-12-21-transfer-controls/source/README.md) | RA-Bench `a979505a` / `5c39eda7`，110 场景归 81 来源、64 与 HumanProof 交；V2V-Bench 41 条格式验收、SynthForensics `610aac82`、UNICBench `bc436358` 仅供追踪 | Wan2.2 或 Wan2.1 I2V、参考编辑均不等于 H/W T2V；传播前标准化不等于原生共同支持。来源、许可或隔离缺件；不挪作新增实拍。 |

外库键来自各版文件名，仅作重叠报警，不断言跨库同源。GenVidBench 不等于 GenVideo-N3。旧库和未覆盖的异名转载、变体、镜头重剪及跨库内容簇均未排净。

## 准入与停点

同库[旧回执](../../R-016-snn-robustness-plan-20261127/AIGVDB_REAL_CALIBRATION_20261210.md)记录库卡声明 CC-BY-4.0；不能替代逐条实拍身份、上游权利及项目用途批准。所有新候选的内容近重复、文件 SHA、原生宽高/SAR/旋转、帧率、完整 PTS/time_base、编码、像素格式及重编码历史**未知**。需由有权方盲查封存重叠，不由本线查看封存。[旧 989 的格式证据](../../2026-12-04-snn-propagation/mechanism-a/AR3_REVIEW_20261216.md)是 H 960×544/24、W 832×480/16，均 H.264；同期真片只有 23 条同 H 帧率且几何不同，无同 W 帧率。旧层不能外推给新增键。

| 用途（各自冻结、整簇互斥） | 已准入 | 还缺什么 |
|---|---:|---|
| 训练扩充 | 0 | 训练用途权、实拍来源及生成版本、去重签收、原生窗和输入资格；不能拿筛查片回填。 |
| 复验校准 | 0 | 未曝光独立真片和目标分布、误报分辨率及冻结规则；不得复用旧校准。 |
| 未曝光复验 | 0 | 新来源资格、独立盲审、按实际独立簇数定精度/对照/停线，锁方法后再开。 |
| 终测 | 0 | 另行授权、单独封存、触发与访问记录；本次不预分配。 |

建议仅把同库作为将来资格核验的首选；若不能证实独立和权限，维持停止。T2V 不强求视频母片；同名仅为来源/文本关联。即使通过独立性，也只能先问分布内复现。要排除格式捷径须有真假共同原生支持；同源编辑归因另需输入、任务和首出绑定，平台主张另需实发和回收凭据。无新增准入，不套旧配额。

## 清单复算

在云端项目根，以下只验证，不写入或分组。逐键候选为 `metadata-only.jsonl.gz`（末级目录内，解压后 SHA 见 [quarantine.json](quarantine.json)），逐行保留来源键、清单分区、候选文件名和未分配标记。`c37b1d8` 初版因 JSON 键顺序未通过字节核对，名单和数值不变；`eea9106` 固定排序，三种进程哈希种子复算一致。首版现场留在云端。

```sh
run=runs/snn_ab_20261213_v1/opt_b/retention_b_v1/f0678ffcdd1d157044202b0a32094844af532ec5
base=$run/materials-46a16c40db0765c9d693cf6a5e8d3a42a77d7d23
last=$run/quarantine-eea9106b7996246fa62406b16ce1225cacbba1b3
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/$base"
/root/miniconda3/bin/python -B "$base/materials.py" --verify
/root/miniconda3/bin/python -B "$last/quarantine.py" --verify
```

本地可选重建公开索引：[public_index.py](../../../../research-code/snn_mast_baseline/retention_b/public_index.py) 无参数输出 gzip（解压后 SHA 见 [materials.json](materials.json)）；`--block-test` 只输出被全 test 签名命中的 train/val 条目，摘要见末级回执。脚本只读公开目录，无成员提取接口。[历史键复算](../../../../research-code/snn_mast_baseline/retention_b/materials.py) · [风险隔离](../../../../research-code/snn_mast_baseline/retention_b/quarantine.py)。
