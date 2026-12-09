# G2 公开资源准备：公开下载与单锚点冒烟完成

后续更新：P工程错误已修复，独立attempt2成功，原输入/seed与25步不变；86.28秒，峰值allocated 4,359,683,072字节。O/V/P工程管线通过，不代表科学主张成立。详见 [修复报告](P_DEVICE_FIX_REPORT.md)。P0已完成，P1与P3/P7已派发执行准备，独立开发数据审查仍在运行。

更新（11/25 11:18 北京时间）：公开清单已于 02:28 下载完成，主执行者本次逐项核对完整回执、当前文件数/大小及最终集写权限。Wan31、DINOv3 2、CaDet11、AIGVDBench1000、KIVI218、Open-Seedance957均完成；后两者只读封存。DF26与来源映射未解的七个商业生成器仍不在已完成范围。AIGVDBench首次网络中断，4MiB分段续传于02:26成功，总状态已对账保留原失败。所有紧凑回执在receipts/。

空prompt编码一致性已通过。V耗时16.82秒、峰值allocated 1,279,214,592字节；P因CPU/GPU张量设备不一致失败，并非OOM。原失败保留，已派gpt-6.1-sol修复工程问题，以同参数同seed单独复跑；没有用无效P作科学判断。另派P0和独立数据就绪审查。以下为初始执行记录，状态以本更新和STATE最新条目为准。

2026-11-24，首次进度快照约北京时间 23:00。授权依据为 R-012 的 HANDOFF_G2_PREP，以及用户明确答复“尚未授权，先完成公开资源”。DF26 未获取、未绕过授权。没有训练或最终集推理。

## 已完成并核实

- 服务器 `seetacloud-b`（48643）环境自检通过：RTX 3080 Ti 12 GB，torch 2.8.0+cu128、diffusers 0.39.0、transformers 4.57.6、timm 1.0.31。没有升级环境。实测数据盘约 120 GiB 可用，下载前约 121 GiB。详见 `receipts/ENVIRONMENT_RECEIPT.json`；单项下载计划另外保存下载前的精确剩余字节数。
- CaDet 完成 11 文件、49,929,417 字节，逐文件 SHA256 与可用 LFS SHA256 核对；revision `e6a58309380b2fa2a3572a535fd63202157a1210`。见 `receipts/CaDet_RECEIPT.json`。
- G1-A001 的 O 输入完成：49 个不同原生时间点，16 fps，832×480，libx264/CRF18/medium/yuv420p，无音频。原视频 SHA256 与 G1 清单一致，使用 ffprobe 4.4 的 `pkt_pts` 字段；没有重复或插值帧。O 文件 SHA256：`281485c000c13a8a7fd60462ad88a3624bde1fd84c3ab2e24c5ae4a98795cb45`。见 `receipts/INPUT_RECEIPT.json`、`receipts/O_FILE_RECEIPT.json`。V/P 尚未运行。
- AIGVDBench 十个压缩包的 central directory 已用 HTTP Range 读取，未下载全库。真实、HunyuanVideo、Wan2.1 的 3,000 个 test ID 均能准确对应同名成员。每次分段响应严格要求 HTTP 206、正确 Content-Range 和长度。

## 开发集选择与来源审查

固定 AIGVDBench revision：`bf48acaa4920990af3dd2a511ea88e63354df305`。从官方 `Split/test.jsonl` 按原顺序取前 N 个合格视频，排除规则在下载前确定，不看画面或分数挑选。

训练候选表有 2,000 行、828 个不同 `source_video_id`，已检查全部候选，而非只检查 24 个锚点。test 中有 3 个片段与其共享来源，分别为 `--5Uy5YZMjA`、`-NcgYRAkdnM`、`-NIP2zgVsRY`；真实及两种同名生成版本都应用该排除。

| 本次可验证的下载计划 | 文件数 | 原始来源组数 | 纳入角色 |
|---|---:|---:|---|
| Real | 600 | 596 | 开发真实对照 |
| HunyuanVideo T2V | 200 | 199 | 未见生成器候选 |
| Wan2.1 T2V | 200 | 199 | 同 VAE 族，单列 |
| 合计 | 1,000 | 596 | 不是 1,000 个独立来源 |

两种生成版本共用同一批 199 个来源组，属于 Real 的来源子集。计划解压后 3,732,296,837 字节，压缩有效载荷 3,731,701,470 字节。完整拉取清单见 `receipts/AIGVDBench_DOWNLOAD_PLAN.json`，来源统计见 `receipts/SOURCE_AUDIT.json`。提取时核对 ZIP 成员名、大小和 CRC32，再记录 SHA256；未计算完整远程压缩包的 SHA256，不作该项声明。下载完成不等于输入时长/原生 PTS、模型预处理和科学可比性全部验收。

**闭源部分仍有真实阻塞。** Sora、Kling、Gen3、Luma、Pika、Vidu、Jimeng 各有 2,000 个数字文件名，无法直接匹配 test 的原始 Video_id。已核对[官方仓库](https://github.com/LongMa-2025/AIGVDBench)及[作者在 issue #1 的答复](https://github.com/LongMa-2025/AIGVDBench/issues/1#issuecomment-4134342419)：闭源视频全部用于测试，对应真实参照取 real test 前 2,000 条。答复没有明确数字编号与 test 行号的一一对应关系。不能据此猜测从 0/1 开始编号或默认数字排序即 test 顺序，因此未批量下载这七组、未把它们标为通过来源独立性审查。作者答复存于 `aigvd_split_author_reply.json`。当前子集不满足交接预期的多商业生成器覆盖，不能用于替代原定核心判断。

## 进行中的公开下载

| 资源 | 固定 revision | 范围/计划大小 | 当前可声明状态 |
|---|---|---|---|
| Wan2.1 T2V 1.3B | `0fad780a534b6463e45facd96134c9f345acfa5b` | 全部 31 文件，28,935,653,511 字节 | 下载中 |
| DINOv3 ViT-L/16 | `30c1109559f65dea34316b0d4842d35c5771fe11` | config + safetensors，1,212,348,311 字节 | 下载中 |
| KIVI | `70bf824c5c048376d264dc9cbc4d46d8ba2c38b1` | 218 文件，2,538,662,679 字节 | 下载中，未封存 |
| Open-Seedance 2.0 | `5e6aeec3a63fb988f88c63df0c784799d14202ee` | 955 视频 + 2 文档，约 9.09 GB | 队列中，未封存 |
| AIGVDBench 可映射部分 | 上述固定版本 | 1,000 文件，约 3.73 GB | 提取中 |
| DF26 | 无 | 用户尚未授权 | 未尝试 |

KIVI 的 README 说明 archives 含成片、分段视频和辅助材料，与 videos 中成片重叠，但**不是已核实两个包字节相同**；本次仅取 videos 及仓库说明。216 个视频文件为 108 个原始成片及 108 个压缩衍生物，两个生成器共用 54 个 prompt，不能把压缩副本当新增独立样本。Open-Seedance 统计包括两个大写 `.MP4` 扩展名文件，不能仅计小写扩展名。

最终集仅下载、计数、计算哈希。完成核验才写 SEAL_RECEIPT、chmod 移除写位并追加 SEAL_LOG。KIVI/Open-Seedance 没有可直接比较的原始 YouTube 来源 ID，来源重叠写“尚未建立”，不写零；DF26 未授权也意味着所需最终真实对照尚缺。

## 执行入口与恢复

远程根目录 `/root/autodl-tmp/cvpr27`，脚本、日志、实时状态在 `runs/g2_prep_20261124/`。`PREP_STATUS.json` 是本次有限任务的实时执行状态；本地 `receipts/PREP_STATUS.json` 只是快照。已启动 `run_public_prep.py`，带进程文件锁，独立于交互 SSH 存活；它不创建定时任务、不派发新会话、不运行训练。

模型大文件普通整流下载出现长时间低吞吐/停滞，已试验普通传输、严格 Range、平台学术加速与 Xet。Xet 两次有界探测未完成；没有把探测当下载成功。现使用可恢复分块、最终整体 SHA256 校验；下载速度仍慢，不给未经实测的完成时间承诺。脚本语法检查通过，Range 提取已在真实文件上通过 CRC 校验。完整下载、封存及 GPU 阶段尚不能验收。

任务链：公开模型、最终集、可映射开发子集下载 → Wan 完整回执成功 → CPU 计算空 prompt 嵌入并与 WanPipeline 正常 encode_prompt 逐元素核对 → 一锚点 V/P 冒烟。VAE 使用 bf16/tiling/slicing，P 采用 WanVideoToVideoPipeline、CPU offload、固定 49 帧/832×480、50 步后 25 步、strength 0.5、flow shift 3、固定 seed 规则。GPU OOM/非有限值会保存失败回执后停止，不自动减分辨率、帧数或换种子。V/P 成功时保存峰值显存、耗时、SHA256 与中间帧。

空嵌入、V/P、最终封存尚未实际成功，当前代码准备不能代替结果回执。三项运行锁仍未冻结，也未启动 G2 训练或并发讨论中的 T1–T5。

## 草案解释纠正

- `guidance_scale=1.0` 关闭 CFG，但空 prompt embedding 仍进入文本条件通路；草案“避免引入文本条件”不准确。
- 共用同一个 VAE 不意味着 P−V 差值只来自额外生成证据；画质、运动、内容变化与编码控制仍然必要。

这些说明不构成采用新的方法主线或冻结运行参数。浏览器工具曾提示可更新，本次未升级。
