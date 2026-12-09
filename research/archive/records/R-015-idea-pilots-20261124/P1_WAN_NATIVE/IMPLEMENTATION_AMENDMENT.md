# P1 实现更正（结果前冻结）

2026-11-25。24锚点严格过滤eligibility_status=eligible；原始CSV29行不能全部运行。中心连续原生49帧、原生fps/整数PTS映射，不覆盖G2的16fps合同。空间aspect-preserving area downscale cap720后中心crop到8倍数，O/V同母版。FFV1 gbrp无损输出逐字节验证RGB复解。

首源untiled720 49帧V生成OOM，生成改为显式default tiling/slicing；首源成功40.60秒、peak1.805GB。第一次PTS读取无pts字段用原生pkt_pts修复；第三次完成O/V但JSON PosixPath序列化失败，第四次修复并重跑，所有日志保留。

首源官方untiled720 K24W13 batch1亦OOM，720未分块主合同标blocked，不能把tiled称透明优化或官方精确复现。依赖av缺失补装av19.0.2（日志保留）。240强制tile128/stride96仅数值敏感性：像素MSE1.6469e-4、maxabs.875；E MAE1.6094e-4、相对L1 5.52%；Ppk .31082→.33932，delta+.02850。不据此推断default720等价。

接下来分别运行：预声明cap480 untiled官方支持敏感性；cap480 tiled配对实现敏感性；cap720 tiled显式实现条件。各自单独AUC/配对区间，不跨实现混合标定，不沿用官方bundled calibration宣布FPR。母版生成tiling与测量tiling分别记。24母版完成后先让B使用GPU；scan按统一flock排队。未跑条件不写negative。

主代理独立审查新增：P1生成V采用uint8→bf16→除127.5减1，diffusers P采用fp32归一化后cast bf16；256灰度中128值不同，最大绝对差.0038757。P1不静默重算；该轴包括归一顺序及tiling实现因素，不能称纯架构因果。P2统一fp32归一后bf16的V另作敏感性。P5图像特征为量化V输出后的fp32 ImageNet归一，与VAE内部归一是不同环节。
