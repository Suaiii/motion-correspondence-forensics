# 交接：G2 准备工作（下载与环境）

2026-11-24 编写，同日数据盘扩容后重写。执行人照本文操作即可；背景见同目录 [REPORT.md](REPORT.md) 与 [RUN_LOCK_DRAFT.md](RUN_LOCK_DRAFT.md)。

## 0. 先知道的事

- 服务器：`ssh -p 48643 root@connect.westb.seetacloud.com`。密码向用户要，**不得写入任何文件**。配置为 RTX 3080 Ti 12 GB、440 GB 内存、48 核。
- 项目目录 `/root/autodl-tmp/cvpr27`。Python 使用 `/root/miniconda3/bin/python`（非交互 SSH 的 PATH 里没有 python3）。
- 磁盘：数据盘已扩容到 200 GB，11/24 实测剩余 **121 GB**。本文全部下载加上 G2/G3 中间产物约需 55–60 GB，余量充足。大文件一律放数据盘，不放系统盘。
- 环境已就绪（11/24 核实）：torch 2.8.0+cu128、diffusers 0.39.0、transformers 4.57.6、huggingface_hub 0.36.2、accelerate 1.16.0、timm 1.0.31、opencv-python-headless、ftfy、sentencepiece、safetensors、imageio-ffmpeg。**不要升级 torch。**
- G1 产物已在本机 `runs/g1_anchor_lock_20261121/`（selection、verify、src），无需再传。
- 网络：Hugging Face 走镜像，先执行 `export HF_ENDPOINT=https://hf-mirror.com`。需要时可用 `source /etc/network_turbo` 开启 AutoDL 学术加速。

开工前跑一次环境自检：

```bash
P=/root/miniconda3/bin/python
$P -c "import torch,diffusers,transformers,timm;print(torch.__version__,torch.cuda.is_available(),diffusers.__version__,transformers.__version__,timm.__version__)"
$P -c "from diffusers import WanPipeline, AutoencoderKLWan; print('ok')"
nvidia-smi; df -h /root/autodl-tmp
```

## 1. 下载清单

统一用 `huggingface-cli download <repo> [--repo-type dataset] [--include ...] --local-dir <目录>`。每项下载完成后，在目标目录写一份 `RECEIPT.json`，记录 repo、revision（commit hash）、文件列表、每个文件的 SHA256 和大小、下载时间。

| # | 内容 | 仓库 | 大小 | 放哪（相对 `/root/autodl-tmp/cvpr27/`） | 作用 |
|---|---|---|---|---|---|
| 1 | Wan2.1 T2V 1.3B（全量） | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | 28.9 GB（其中文本编码器 22.7 GB） | `models/wan21_t2v_1.3b/` | 从真实锚点生成 V、P 两臂训练样本 |
| 2 | CaDet 权重 | `Jack97/CaDet` | 0.05 GB | `models/cadet/` | 最强基线（VAE 往返配对训练） |
| 3 | DINOv3 ViT-L/16 | **`timm/vit_large_patch16_dinov3.lvd1689m`**，只下 `model.safetensors`、`config.json` | 1.2 GB | `models/dinov3_vitl16/` | 检测器骨干。timm 副本无需申请；使用时遵守 DINOv3 License |
| 4 | AIGVDBench test 子集 | `AIGVDBench/AIGVDBench`（dataset），**不整库下载** | 约 15 GB | `data/dev_test/aigvdbench/` | 开发测试集，见第 3 节 |
| 5 | DF26 | `DF26/DF26`（dataset，需授权，见第 4 节） | 文件列表显示约 0.8 GB，真实片段目录待确认 | `data/final_sealed/df26/` | 最终集：Kling 3.0、Veo 3.1、Wan 2.6、Grok 等 |
| 6 | KIVI | `wcxhimself/KIVI-Generated-Videos`（dataset） | `videos/` 2.5 GB，`archives/` 6.1 GB | `data/final_sealed/kivi/` | 最终集：MiniMax H3、Seedance 2.5。先确认 `archives/` 与 `videos/` 是否重复，重复就只下 `videos/` |
| 7 | Open-Seedance 2.0 | `HelioAI/Open-Seedance-2.0-Videos`（dataset，CC-BY-NC） | 9.1 GB | `data/final_sealed/open_seedance2/` | 最终集：Seedance 2.0 |

KIVI 和 Open-Seedance 只有生成片段，真实对照按 VAE Rhythm 论文的做法使用 DF26 的真实片段。

## 2. 空 prompt 嵌入（加速，可选但推荐）

P 臂的 prompt 固定为空串，每次运行都加载 22.7 GB 的文本编码器很慢。做法如下：

1. 用 `transformers.UMT5EncoderModel` 和 `models/wan21_t2v_1.3b/` 下的 tokenizer，按 WanPipeline 的方式（max_sequence_length=512）编码 `""`，保存为 `models/wan21_t2v_1.3b/empty_prompt_embeds.pt`，并记录形状、dtype 和 SHA256。
2. 抽查一次：WanPipeline 正常传入 `prompt=""` 得到的嵌入，应与保存的结果逐元素一致。

之后加载 pipeline 时设 `text_encoder=None`，并传入 `prompt_embeds`。文本编码器文件保留，不用删除。

## 3. AIGVDBench：只取 test 子集

- 划分文件 `Split/test.jsonl` 共 3000 行，只有 `Video_id` 和 prompt 两个字段。
- 视频按生成器打包成大 zip：`ClosedSource/*.zip`（11 个）、`OpenSource/{T2V,I2V,V2V}/`、`Real/Real.zip`（94 GB）。全库 378 GB，扩容后也不整库下载。
- 方法：用 HTTP Range 读取每个 zip 的 central directory，找出 test 对应的成员，只拉这些成员的字节。可以用现成的 `remotezip` 包，也可以自己写。
- **先确认命名关系**：test 的 `Video_id` 在各生成器 zip 里叫什么（生成视频是否与真实视频同名或能一一对应）。弄清之前不要批量拉取。
- 规模：真实片段 600 条；生成器约 8 个，每个 200 条（Sora、Kling、Gen3、Luma、Pika、Vidu、Jimeng，再加 1–2 个开源 T2V）。**Wan 单独列出**，因为它和我们的 V/P 用的是同一个 VAE。一律按 test 文件顺序取前 N 条，不看画面挑选。拉取前先估算总大小。
- **去泄漏（必做）**：AIGVDBench 的真实片段来自 OpenVid，而 OpenVid 与我们的训练源 Vript 有 78 个共享的 YouTube 源视频。真实片段 `Video_id` 的前 11 个字符就是 YouTube ID。凡是出现在 `runs/g1_anchor_lock_20261121/selection/vript_candidate_table.csv` **任意一行**（不只 24 个锚点）`source_video_id` 中的，一律剔除，并记录剔除数量。

## 4. DF26 授权（需用户本人操作）

1. 登录 Hugging Face，打开 https://huggingface.co/datasets/DF26/DF26 。
2. 填写姓名、单位、国家、机构邮箱和用途。用途可写：*Evaluation-only benchmark for AI-generated video detection research; no generative model training.*
3. 勾选 4 个同意项（不训练生成模型、不向第三方再分发、遵守 DF26 许可、信息属实）后提交，系统会自动批准。
4. 在 https://huggingface.co/settings/tokens 创建一个 **Read** 类型的 token，交给执行人。
5. 执行人只在服务器当前 shell 里用 `read -s HF_TOKEN; export HF_TOKEN` 输入，**不得写入文件或 shell 历史**。

DF26 有 197 条真实片段来自 OpenVid，下载后按第 3 节的源 ID 规则检查与训练源的重叠，只报告重叠数量。

## 5. 最终集封存规则（必须遵守）

`data/final_sealed/` 下的 DF26、KIVI、Open-Seedance 是方法冻结后才能使用的最终确认集。

- 允许：下载、计算 SHA256、计数、用 ffprobe 读取时长/分辨率/编码等元数据、按源 ID 去重检查。
- **禁止**：观看画面、抽帧、运行任何模型或检测器、计算任何分数。
- 下载完成后执行 `chmod -R a-w data/final_sealed/<name>`，并在 `data/final_sealed/SEAL_LOG.md` 中记录日期、执行人、文件数和总大小。

## 6. 冒烟测试（下载完成后、G2 之前）

在 G1 第 1 号锚点（`G1-A001`，路径见 `anchors.csv`）上按 RUN_LOCK_DRAFT 的输入合同做一次：

1. O：49 帧、16 fps、832×480 的窗口；
2. V：Wan VAE 编码后再解码；
3. P：SDEdit，strength 0.5，空 prompt 嵌入，guidance 1.0，seed 按草案规则生成；
4. O、V、P 统一用 libx264 CRF18 编码。

需要记录峰值显存（`torch.cuda.max_memory_allocated`），以及 V 和 P 各自的耗时。

**12 GB 显存注意**：草案按 24 GB 估算。显存不够时按顺序尝试 VAE tiling/slicing、`enable_model_cpu_offload()`。仍不够就停下报告，**不要擅自改帧数或分辨率**，这属于运行锁内容，需要用户决定。

产物放在 `runs/g2_smoke_<日期>/`。交回：峰值显存、每个版本的耗时、O/V/P 的 SHA256、所用 diffusers/transformers 版本，以及 V、P 各一张中间帧（这些是训练侧锚点，允许查看）。

## 7. 交回清单

- [ ] 环境自检输出
- [ ] 各下载项的 RECEIPT.json，以及下载前后的 `df -h`
- [ ] 空 prompt 嵌入文件及一致性检查结果
- [ ] AIGVDBench 命名关系说明、拉取清单、去泄漏剔除数
- [ ] DF26、KIVI、Open-Seedance 的 SEAL_LOG（计数、大小、源 ID 重叠数）
- [ ] 冒烟测试报告

**不在本交接范围内**：运行锁的三项（P 强度、检测器骨干、δ）由用户确认；G2 训练在用户确认之后才启动。
