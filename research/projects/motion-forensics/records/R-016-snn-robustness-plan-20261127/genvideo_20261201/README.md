# GenVideo 数据准备，2026-12-01

数据盘扩容至 250 GiB 后，公开 GenVideo-Val ZIP 已完整下载，SHA-256 与 ModelScope 发布值一致。云端已解压并逐项核验 18,584 个媒体文件，包含 10,000 条 MSR-VTT 和十个生成来源的 8,584 个媒体文件。Pika 轻量版的 10,000 条已逐条验收，9,780 条满足统一采样要求，220 条可解码时长不足。见 [全量验证包回执](val_full_complete.json)。

扩大后的清单为 `/root/autodl-tmp/cvpr27/data/genvideo_n3_20261201/development_full/manifest_matched_3fps_9780_per_label.jsonl`。它包含 38,044 条，共 19,560 条训练样本、100 条校准视频和 18,384 条开发评估样本。10,081 条 Kinetics-400 通过训练标注、解码与哈希验收，按可用 Pika 的 9,780 条数做等量选择。验证归档另有 10 条 WildScrape 因可解码时长不足而排除，90 条通过解码的文件因资产 ID 或哈希重复而排除。训练与评估均用同一 3 fps 采样节奏。四个匹配臂和 ANN 参考臂均通过扩大清单最终版的 22 条素材 GPU 冒烟，日志位于 `/root/autodl-tmp/cvpr27/runs/snn_mast_genvideo_n3_20261201/full_data_9780_smoke/run.log`。所有媒体和完整评估输入留在云端。容量检查时数据盘剩余约 21 GiB。见 [扩大清单回执](expanded_receipt.json)。

此前 3,844 条清单上的两项单种子试跑均已完成。统一采样条件下，两臂 AUROC 为 0.779 和 0.776，低于 N3 约 0.85 的目标。两臂同时改变输入积分与离散化，科学判读需要四个匹配臂及冻结协议。见 [各生成来源与固定阈值结果](development_summary.json)。

## 初始开发清单

可运行的干净基线开发清单有 **3,844 条**。基线只使用此清单中的原始条件。

| 用途 | 数据 | 数量 |
|---|---|---:|
| 训练真实 | CVDF Kinetics-400 官方训练分片 | 1,500 |
| 训练生成 | GenVideo 作者发布的 GenVideo-100K Pika | 1,500 |
| 阈值校准 | GenVideo-Val MSR-VTT | 100 |
| 开发评估真实 | GenVideo-Val MSR-VTT | 150 |
| 开发评估生成 | GenVideo-Val 的十个生成来源 | 594 |

服务器项目根目录为 `/root/autodl-tmp/cvpr27`。数据在 `data/genvideo_n3_20261201/`。统一采样节奏的入口为 `development_v2/manifest_matched_3fps.jsonl`，清单 SHA-256 为 `82a2c908d63130209ff2699514c985f5169c712145f956af32e79630197e192b`。原始 8 fps 试跑清单为 `development_v2/manifest.jsonl`，清单 SHA-256 为 `53d139f6d14abdd3e6b81eb6adfce3bbed6f5b7557948f5c3f86e7be5240d99d`。下载日志、逐条解码与哈希回执也在服务器该目录。

- Pika 已提取 10,000 条，整包 SHA-256 与发布值一致。采用作者公开的轻量版，论文所用 10,000 条 Pika 与 10,000 条 Kinetics-400 的精确训练 ID 尚缺。 [GenVideo-100K](https://modelscope.cn/datasets/cccnju/GenVideo-100K)
- Kinetics-400 从官方训练分片分批流式提取。24 个分片共落盘 3,480 条，另有早期试取 136 条的回执。入选 1,500 条逐条匹配官方训练标注中的 YouTube ID 与起止时间，覆盖 380 个动作标签。 [CVDF Kinetics 下载说明](https://github.com/cvdfoundation/kinetics-dataset)
- GenVideo-Val ZIP 使用固定版本的中央目录和有界范围提取。下载了 250 条 MSR-VTT 和 596 条生成视频，后者覆盖十个来源。验收后 594 条生成视频入选。WildScrape 本轮抽样范围为常规视频文件，公开 ZIP 内的 GIF 另计。 [GenVideo 官方发布](https://modelscope.cn/datasets/cccnju/Gen-Video)
- 本轮对 5,188 个文件逐条做 SHA-256 和 PyAV 解码检查。拒收 67 条，另去除 1 条重复文件。最终清单的 3,844 个资产分组键和文件哈希都唯一。Kinetics-400 按 YouTube ID 分组。生成视频使用发布资产 ID，生成提示、源图和内容近重复关系仍待核查。
- 250 条 MSR-VTT 在初始 8 fps 目标网格均有 4 个重复帧位置。仅以重复源帧数量给开发集打分，整体 AUROC 为 0.99916，十个生成来源的宏平均 AUROC 为 0.99915。该试跑保留为帧率偏差诊断。
- 统一采样对照对两类都在 3 fps 时间网格取 4 张不同的源帧，再按同一顺序填充 8 个模型输入位置。3,844 条全部通过逐条采样验收，重复次数打分的 AUROC 降至 0.5。该对照改变了 MAST 的 8 fps 输入协议，保留原始文件和原分组。媒体来源与编码差异仍可影响结果。
- 整流获取 Kinetics-400 遇到超时，后改用并行分片与可重试范围读取。第一轮严格禁止重复帧的解码验收拒绝了全部 250 条 MSR-VTT，保留了旧日志。第二轮按上述显式重采样合同验收。服务器数据盘下载后约余 5.5 GiB。数据与权重留在服务器。
- 两套采样设置分别在服务器目录 `runs/snn_mast_genvideo_n3_20261201/` 下运行，日志为 `run_clean.log` 和 `run_matched_3fps.log`。两套设置均完成了 10 条素材的双臂 GPU 冒烟，各臂完成一轮训练并生成预测。整批试跑用冻结 X-CLIP 提取特征，i0d0 与 i1d1 各用种子 2025 训练 10 轮，批量大小 8。完整训练状态及结果以对应日志为准。

轻量回执见 [数据分布与解码结果](receipt.json)、[来源与哈希核验](lineage_check.json)、[Pika 下载回执](pika_complete.json)、[验证 ZIP 回执](val_complete.json)、[重复帧诊断](sampling_diagnostic.json) 和 [3 fps 对照验收](matched_3fps_receipt.json)。完整的 N3 判读仍需规定规模、协议和各匹配臂。 [MAST v3，实验协议](https://arxiv.org/html/2605.05895v3)
