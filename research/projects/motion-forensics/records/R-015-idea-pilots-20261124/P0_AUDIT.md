# P0 原文与官方代码核对

2026-11-25。只读审查，未训练、未访问 final_sealed。原文 arXiv:2611.21114v1（全文含补充），官方仓库 main API 固定 commit `a92f5988b93f4bd36ac2bcf7ea52e2606d835b8f`（2026-11-17）；HTML、commit 回执及代码 zip 存 p0_sources。源码引用均相对该仓库。已有 R-013 已读：不重复 MAST/SpikePose 查新，其 SNN 创新边界继续成立。此审查不是独立复现。

## 四处更正与机制边界

1. A 层证据比摘要强，但不是“所有潜空间模型必然有可测周期”。论文36个窗口匹配变体中30个Holm校正显著，Gen-2/Pika低于真实；近静态和尺度失配削弱信号。压缩因子不能单独推出可检测节律，闭源观测周期不能当已验证架构。
2. 撤回“存活未知”：正文Fig7、补充S6已做对称x264 CRF23/28/33/38、720→540/360和运动补偿插帧1.25/2倍；100真实+每个10生成器15条，首2.5秒，标定真实不处理。Ppk在CRF28变化小，缩放/插帧后高于机会；重退化下比较区间跨0。未覆盖所有任意fps转换、多代转码或神经增强，须本地开发集复核。
3. P3应区分论文复现控制、我们的扩展控制。原文已有matched x264约49%与VAE往返约90% AUROC，且发现真实HEVC B-pyramid弱周期4、ViF 24→16周期2。此前粗Sobel/参考PSNR不能等同论文统计量。
4. 输入合同风险仍值得实验，但CaDet本身不依赖连续帧节律：源码 cadet/frames.py 读首31帧，缓存0,2,…30，短片均匀重复；实际8帧为0,4,…28。方形中心裁剪→bicubic256→JPEG95。artifact测试center crop224，语义路径resize224、ImageNet归一化；均按原生解码索引，不统一16fps。故不能把CaDet成功或失败解释为周期读出成功/失败。

## 零样本精确定义

video.py、scan.py、stats.py：Wan2.1 VAE后验mode、bf16。输入[-1,1]，K24起点×W13窗口，需要36连续帧；33帧用W9单列。每窗口逐帧RGB MSE E[k,j]，排除j=0后对同一绝对帧减跨窗口均值，再平均并除全表平均误差得r(k)。C4/C8为去均值r的谐波梳方差占比；Ppk是4倍零填充后2.5–9帧周期范围最大归一化periodogram。零填充不增加信息。不要拿逐视频RGB差分/锐度FFT冒充它。相位图减真实均值曲线仅用于可视化/相位浓度，检测分数不减。

扫描前双方统一area仅缩小至cap480或720、不放大；x264 medium CRF23、GOP32/keyint_min32、sc_threshold0、bf2、yuv420p、保留帧率。此为测量预处理，传播操作后仍会再编码一次，必须记录。portable关闭汇编并单线程以提高跨机器一致性。默认编码因CPU/thread而变；不能据单条Ppk微小差异宣称效应。原生PTS仍需自建台账，官方平均fps probe不能替代逐帧PTS审计。

## CaDet训练配方及后处理

原文S3/S4，cadet/{frames,models,train,augment,detector}.py及engine：共同冻结DINOv3 ViT-L/16，artifact LoRA fused-qkv rank16/alpha32/dropout.05。generic head以配对两侧均real训练，artifact head区分往返；最终CLS和8/12/16层patch均值/标准差时间平均→LN/256 GELU/dropout.2。两BCE等权。AdamW wd.05、adapter1e-4/head1e-3，8epoch bf16、1warmup+cosine、batch8×accum3；RandomResizedCrop224 scale.8–1和翻转，final checkpoint。GF仅配对训练且以heldout pairs选checkpoint。Semantic为Effort残差SVD，fp32 11epoch、Adam2e-4/wd5e-4，无schedule/clip；每帧独立训练，clip平均概率再logit。两路径各以3000验证真实标定z再相加。公开分数不是概率，artifact-only/GF/full不得混称。

配对engine四VAE均衡抽样：Wan2.1/Hunyuan/CogVideoX约4×时间，LTX8×。首4000对每源一次，G256/360/480/720权4:2:2:1，额外1333对重复源、G256/360；515验证对393独立源。共享trim0–3、delivery480/720/1080；20%运动补偿插帧1.25/1.5/2，25%重复模式且互斥，适用时30%降至16fps；重复模式双方先降8–15fps，仅fake往返，再重复回24/30。共享codec x264/x265各半、CRF18–28、B0–8、B-pyramid50%、GOP12–250。相同参数不等于相同内容/画质，更不消除既有编码历史。

## VAE压缩和依赖

官方vaes.py已核实wrapper契约：Wan2.1时间4空间8，Wan2.2时间4空间16，Hunyuan时间4空间8，CogVideoX时间4空间8但合法输入1+8n（奇数latent限制），LTX时间8空间32合法1+8n；其余为1+4n。均3D时间耦合，不能与无耦合逐帧图像VAE混为一类。posterior mode且输出长度必须一致。当前审查没有取得Mochi/SVD官方实现并逐层核实，因此不把“6倍/无时间压缩”升级为已核实；P1保留两条件待单独源码核对，尤其SVD无压缩也可能有temporal decoder耦合，不能作为无时间耦合负对照。当前Wan可启动；其他VAE须独立权重revision、config、许可与合法形状冒烟。论文支持与wrapper契约不等于所有候选完整架构审计已完成。

## 解释与统计硬边界

V/P不能分开仅约束本读出和样本量下可排除效应，不证明无额外证据；跨模型分开也可能是内容/画质/运动变化。均值胜有限读出不否定所有SNN。24来源仅管线pilot：0/24误报的单侧95%上界约11.7%，不能精确1% FPR；600真实也仅初步低FPR证据，且需另留校准/评估、组隔离。报告来源组bootstrap AUROC/差值区间和二项区间，不把衍生版本/帧计为新增独立样本。最终KIVI/OpenSeedance/DF26保持封存。

来源：https://arxiv.org/html/2611.21114v1 ；https://github.com/showlab/vae-rhythm/tree/a92f5988b93f4bd36ac2bcf7ea52e2606d835b8f 。
