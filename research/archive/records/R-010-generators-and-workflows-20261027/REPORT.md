# 生成器、数据集时效性与制作流程核查

核查日期：2026-10-27，Asia/Shanghai。范围为已有项目证据、论文原文、作者数据仓库与厂商官方文档；没有下载大视频、调用付费生成、连接服务器或启动实验。

## 判断

现有项目生成池偏早代；旧基准仍可用于历史对照和开发，不能单独代表2026年前沿商业生成与编辑成片。此判断针对覆盖，不推出旧数据无效或现有检测器失效。论文发表年份不等于生成器版本年份；平台名也不等于模型版本。没有可靠全网占比资料，不能声称某一种生产方式占多数。

## 数据覆盖

- 项目R-004已审查的RoboVid-SM clean：2000生成片段中990 OpenSora、1003 T2V-Zero、7 OpenAI-Sora；AEGIS Hard Test为111 Kling、107 Sora生成片段。这里仅复用既有清单结论，未重新检查原视频。
- GenVideo官方表覆盖ZeroScope、I2VGen-XL、SVD、VideoCrafter等早代训练来源；既有MAST设置测试含ModelScope、MorphStudio、MoonValley、HotShot、Show-1、Gen2、Crafter、LaVie、Sora、WildScrape。WildScrape是来源池，不能当作单一生成架构。
- GenVidBench v3主要大规模生成来源仍为Pika、VideoCrafter2、ModelScope、Text2Video-Zero，另含SVD、MuseV、Mora、CogVideo及少量Sora/Kling。不能因为论文发表于2026年就视为全2026生成器覆盖。
- ComGenVid作者数据卡列5100条：MSVD真实1700、Sora1700、VEO3 1700。它扩展了商业生成覆盖，但仅两类生成来源；数据卡的Sora名称不能擅自改写为最新版本。
- CoCoVideo-26K覆盖13类商用生成方法，原文Table 1明确Seedance为Seedance-1-0-lite-i2v；还含Gen4 Turbo、Veo3 Fast、Kling2.5 Turbo等。它不是Seedance2.0数据集。作者仓库要求签署许可并邮件申请，尚未申请。

## Seedance 2.0相关数据集

1. FaceVid-Forensics-100K / ARGUS：论文报告10万条、33种合成方法并明确包含Seedance2.0。Hugging Face作者仓库可见FaceVid-Forensics/videos.zip、splits及text_label。已确认有公开数据文件，不等于已核验完整10万条或Seedance分组数。以人脸取证为主，不能无条件作为通用场景基准。
2. PhysForensics-Bench / PIVOT（2026-09-14 v1）：原文Table II总计1464条，其中真实513、Veo3.1 Fast 456、Seedance2.0 495；九类物理事件。IV-A描述使用真实首帧与事件prompt生成后续音视频。论文存在已确认，公开完整下载入口本轮未确认。
3. Seedance2.5：本轮未核实到有明确版本、标签与可用下载的专门取证集；这是本轮检索边界，不是不存在的证明。

## 当前生成器与工具

Seedance2.0官方发布于2026-02-12，支持文/图/音/视频条件、15秒多镜头音视频；Seedance2.5于2026-07-31发布，官方称支持30秒与更强参考/编辑。品牌官网当前列2.5，因此不能继续把2.0称为该系列最新版本。质量提升主要为厂商声明，不是本项目独立测评。

当前有明确文档的其他代表包括Veo3.1、Kling3.0系列、Runway Gen4.5；开源可控实验可考察Wan2.2的T2V、I2V和首尾帧工作流，但不把Wan2.2称为当前全部Wan产品的最新型号。

Google Flow属于创作平台，Veo属于生成模型；ComfyUI是节点式工作流，可连接模型与处理步骤；flow matching是生成模型训练/采样方法，Wan技术报告明确采用DiT结合flow matching。三个概念分属不同层级。

## 制作方式与研究含义

应分轴记录：输入条件（纯文本/首帧/首尾帧/多参考/视频）、操作（生成/延长/编辑/动作控制）、声音（联合生成/独立配音/原音）、成片（单次输出/多镜头拼接/实拍与生成混合）、导出传播历史。它们不是互斥类别。

Flow官方给出Ingredients to Video、Frames to Video、Extend、Insert等；Seedance及Kling官方给出多模态参考、视频编辑和音画生成。因此不能把所有AI视频假设为“先生成若干图再插帧”，也不能假设每条都有唯一参考图可恢复。

建议保留历史基准作连续对照，先审查现有现代商业集的版本、来源血缘与下载许可，再考虑小规模补充新版本和真实制作流程。参考素材溯源候选应区分首帧复制、多参考身份/风格引用、视频动作引用；按资产/作品分组，避免相同参考素材跨训练测试。以上为建议，未替代GSCL采用状态、未建立采集队列。

## 一手来源

- GenVideo作者仓库：https://github.com/chenhaoxing/DeMamba
- GenVidBench v3：https://arxiv.org/html/2501.11340v3
- ComGenVid作者数据卡：https://huggingface.co/datasets/OmerXYZ/comgenvid/raw/main/README.md
- CoCoVideo原文：https://arxiv.org/html/2606.00101v1
- CoCoVideo许可申请：https://github.com/DonoToT/CoCoVideo
- ARGUS论文：https://arxiv.org/abs/2608.06865
- ARGUS文件目录：https://huggingface.co/datasets/XavierJiezou/argus-datasets/tree/main/FaceVid-Forensics
- PIVOT原文：https://arxiv.org/html/2609.15562v1
- Seedance2.0官方：https://seed.bytedance.com/zh/blog/official-launch-of-seedance-2-0
- Seedance2.5官方：https://seed.bytedance.com/en/blog/one-take-creation-flexible-referencing-introducing-seedance-2-5
- Flow官方：https://blog.google/innovation-and-ai/products/veo-updates-flow/
- Veo3.1参考生成：https://blog.google/innovation-and-ai/technology/ai/veo-3-1-ingredients-to-video/
- Kling3.0官方：https://ir.kuaishou.com/node/11216/pdf
- Runway官方API版本记录：https://docs.dev.runwayml.com/api-details/api_changelog/
- ComfyUI官方Wan2.2工作流：https://docs.comfy.org/tutorials/video/wan/wan2_2
- Wan技术报告：https://arxiv.org/html/2503.20314v2
