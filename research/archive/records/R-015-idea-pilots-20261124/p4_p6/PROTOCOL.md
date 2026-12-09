# P4/P6 冻结先导合同（运行前）

2026-11-25。仅已验收开发来源，首源G1-A001，再eligible24按source_video_id字典序；真实标签保持real。母版复用p1_wan_native_20261125/pairs.jsonl中O/V，所有祖先随来源分组。不访问final。GPU共享flock runs/prelim_gpu.lock且P1优先。

P4预测：神经超分可能提高伪造分数；方向尚不确定，不把有变化当机制成立。工具选择官方Real-ESRGAN的realesr-general-x4v3（轻量SRVGGNetCompact，RGB逐帧，无时序上下文，4x模型）；固定代码commit/权重SHA/许可后才运行。O先area缩小0.5，再神经4x并area回母版尺寸；匹配对照同样0.5后bicubic回原尺寸，输出FFV1无损。保留未处理O、down/up bicubic；同一最终codec；PSNR匹配只作为描述性敏感性，不按检测结果选参数。神经处理轴不改变真实标签。插帧及学习视频codec若无可取得固定权重，只列阻塞不冒称完成。

P6预测：弱混合可能降低检测分数；纯PTS变速对按帧索引CaDet应保持分数一致，可作实现sanity。每对O/V双侧对称施加：Talpha(t)=(1-alpha)X(t)+alpha/2*(X(max(t-1,0))+X(min(t+1,N-1)))，alpha=0,.05,.1,.2；RGB float32计算，clip[0,255]后round half to even成uint8，边界复制端帧。alpha0必须逐像素一致。1.25变速分轴：纯PTS以t'=t/1.25、帧像素与数量完全不变；重采样轴目标原fps、按已知原时间t=1.25*t'最近邻，保存索引映射。插帧抽回若尚无神经工具则仅ffmpeg minterpolate传统对照，不能冒充P4神经模型。独立一次x264 CRF23 medium yuv420p重编码，完整命令入回执。

PSNR=10log10(255²/MSE)，RGB全像素平均；零MSE为inf。时间混合/同尺寸超分按同index比较；变速重采样依据索引映射回到原始对应帧，另报告重复/掉帧与时长，不把时间错位失真充当画质损失。LPIPS固定官方richzhang/PerceptualSimilarity AlexNet v0.1权重及torchvision AlexNet hash，[-1,1]输入、RGB、eval/no_grad；若权重不可取得记缺失，不以其他指标冒充LPIPS。处理后CaDet仅用B共享官方3seed接口、采样/JPEG95和独立缓存命名；24来源仅score drift，不校准1%FPR。没有足量配对/独立来源不作正式AUROC与低FPR结论。

停止条件：固定工具一次正常修复后仍无法运行，保存具体依赖失败；不得无限换模型。输出原始命令、版本、输入/输出hash、native PTS映射、失真和分数，正负均保留。学习视频codec候选CompressAI InterVideo/SSF须单列官方可取得权重、运动/熵模型和真实bitstream依赖，当前不宣称就绪。
