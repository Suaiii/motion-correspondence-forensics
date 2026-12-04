# P1 Wan原生49帧首轮结果

2026-11-25。完成24个eligible来源、48个无损O/V母版及cap480官方untiled K24/W13扫描；无训练、无最终集访问。P5另交48份基础DINOv3逐帧特征，不将其算P1方法结果。

预注册主分数Ppk区分O/V的AUROC **0.67882**，来源配对bootstrap2000次95%区间 **[0.59023,0.78477]**；V-O平均差 **0.11319 [0.05970,0.17390]**，19/24来源上升。机制读数C4 AUROC0.72049 [0.60764,0.82817]，平均差0.20296 [0.12074,0.28710]；C8为0.71701 [0.61806,0.82639]。不以C4替换主分数。来源小、来源开发暴露和资格独立复核边界仍适用；区间仅重采样本24组，不代表所有真实来源。

明确倾向：在当前实现与来源上，VAE往返增加可测节律的局部证据成立，可以保留A层继续受控检验；尚不足以称周期由时间压缩必然决定，更不能证明未知生成器泛化。没有不同VAE本地对照，不能完成压缩倍数因果核验。每条E[24,13]、r[24]、Ppk/C4/C8/峰周期、离散相位和傅里叶phase4/8均保留。

关键限制：720未分块生成/测量均OOM，主720合同blocked；V采用default tiling/slicing，uint8先bf16再归一，与后续P2的fp32归一后bf16不同。240强制分块数值敏感性E相对L1约5.52%、Ppk改变+.02850，故分块不是透明优化。480结果不冒称官方720精确复现。720tiled、480tiled配对敏感性尚未全量执行，需后续独立条件；不得混AUC或复用官方标定报FPR。24来源不支持精确1%FPR。

额外VAE资源已固定config/revision/许可：CogX8fc5b281、Hunyuan e8c2aaa6、LTX8984fa25；合计VAE约3.53GB。转移停滞（CogX部分402MB、Hunyuan0、LTX未启动）后终止并保留失败，权重未就绪。LTX config decoder_causal=false，不能统称全部因果decoder。Mochi/SVD仍需官方架构核实。

产物：SCAN480_SUMMARY.json、SCAN480_MANIFEST.json、pairs.jsonl、p1_compact.tgz（E/r及回执）、IMPLEMENTATION_AMENDMENT.md、P5_FEATURE_MANIFEST.jsonl、P5_INPUT_MATRIX.md。远端完整母版/特征保留 runs/p1_wan_native_20261125，未同步大视频。可开始：在明确实现轴下P2统一预处理敏感性、传播条件中的Ppk存活测试；新增VAE须先取得并校验权重。不得将本试点当最终确认。
