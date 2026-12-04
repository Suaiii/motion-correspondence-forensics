# P1执行进展（非最终结果）

2026-11-25：24个eligible来源、48个native49 O/V FFV1母版完成。原生fps/PTS映射和SHA见pairs.jsonl，远端完整回执在runs/p1_wan_native_20261125/G1-*/RECEIPT.json。独立资格复核状态仍如G1，未扩大独立来源数。

720untiled生成与扫描OOM，记录为blocked；V采用显式tiling，归一顺序差异及数值敏感性见IMPLEMENTATION_AMENDMENT。480untiled官方扫描24源全部完成，见REPORT与SCAN480_SUMMARY；不要把部分结果当完整检验。720tiled与480tiled条件尚未完成，不宣称官方720复现。

P5基础DINOv3全48个[49,1024]float32特征均finite/hash收齐；P5_FEATURE_MANIFEST.jsonl的SHA为3f4028a033e3d1029372fb81b32071eac11fe9dfba2029e4a12d84081bd905dd。No LoRA/no JPEG，中心方crop+bicubic224、ImageNet，层最终输出CLS。CPU读出由主代理执行，本项仅特征交付。P5图像特征与phase-scan r轴分开。

额外VAE：固定config/revision/许可已保存，CogX权重.partial402496619bytes停滞、Hunyuan0bytes、LTX未启动；终止无进展下载保留partial，权重未完成。不能将准备状态写成多VAE机制实证。
