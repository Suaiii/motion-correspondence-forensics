# P7 独立复核

2026-11-25。审查者未承担P7实现；只读复核B的p7.py、summarize_p7.py、p7_window4over3.jsonl及P7_WINDOW_SUMMARY.json，不改原结果、无GPU。结论：**同源处理漂移的均值计算成立；漂移/真假间距比只能在基线间距稳定非零时作探索性解释，当前大量ratio不能用于方向去留。** 不支持MAST实际检测失败。

## 复算和计数

窗口版1800行=5臂×24来源×15条件，无error、(generator,source_video_id,condition)重复键0；每条件各臂24来源，键完整。按原始行独立重算全部360项baseline_gap和real_drift，最大绝对差0。汇总每项先要求real原始/fake原始/real处理/fake处理四键齐全、值有限，再按同源组bootstrap，未把帧或衍生版本当独立来源。公开real在Hunyuan/Wan两比较中复用，两个结果不是独立重复；360指标条件亦非360次独立证据。当前为24来源而非1800独立样本。

345项有24来源；15项仅7来源，均为paired_V temporal_residual_centroid_hz：17/24配对母版PTS因FFV1时间基量化被regular_pts阈值判非等间距，因此Hz返回None。该缺失在summary的sources/undefined_sources中有记录，但解释应明确7来源选择子集，不能称24来源Hz结果。original总帧数不同：Hunyuan33、Wan22；真实32/34/40/41，配对32/34/40/41。闭区间[0,4/3]的终点量化也不完全相同，不能写成“完全相同时间采样”。

## 指标实义

p7.py统一最长边<=256、灰度RGB加权；残差为未对齐的相邻灰度差，每帧去空间均值。空间谱质心是该残差rfft2径向频率加权均值（半谱未作共轭边权校正，属于固定实现定义）；时间谱质心是差分残差rfft功率质心，排DC，per_frame单位cycles/sample，Hz除平均dt且仅近等间隔可用。它们不是VAE phase-scan，也不是运动补偿残差。

二阶差分为灰度二阶有限差分RMS；per_second2版本实际按逐步dt求速度再加速度，不能仅理解为fps乘方。Farneback网格轨迹采用前后向误差<=1像素、累计存活mask；accel分别步差和按dt换算。curvature实际是 ||step_t-step_prev|| / ((||step_t||+||step_prev||)/2)^2 的代理量，不是标准切向/法向曲率，包含切向加减速，低运动阈值敏感；存活轨迹随处理改变，需结合counts。以上限制不使同实现漂移无效，但不应把代理量直接称物理轨迹曲率。

## ratio关键限制

360项中**210项baseline gap的95% CI跨0**，其点ratio不稳定；应判“间距方向未确定，ratio不可作漂向生成量级依据”，并继续报告原始gap/drift。脚本条件实际为abs(gap)>1e-8，而文字写gap<=1e-8，二者不一致；负gap合法且符号重要：ratio正=同均值方向、负=背离，不是绝对破坏比例。ratio未给区间，也未传播分母不确定性，不能据点值>1排序或宣称失效。gap CI不跨0也仅描述性，八指标×十五条件存在多重比较，不能从单个区间筛选正式发现。

例：Hunyuan CRF28 temporal Hz gap=-.184，CI[-.906,.575]，漂移=-.01675、CI[-.03149,-.00643]；可说该真实子集指标下降，不能据ratio .091声称向生成移动9%。Wan CRF28 temporal Hz gap=-1.111[-1.756,-.425]，漂移=-.01675，点ratio约.015，是稳定分母下的小量同向漂移；Wan fps30对应ratio约-.91，说明同一指标处理可向相反方向改变。Wan二阶秒单位的gap CI[-16.238,2.874]跨0，即使fps24 ratio .47也不能解释成“走过47%真假距离”。

## 时长与fps混杂的当前结论

汇总明确写whole_video descriptive only/unequal length confounded、窗口为native PTS、MAST_failure_claim=false，属诚实限制；但窗口相同时长不等于消除fps、分辨率和内容混杂。真实约24/30fps、Wan16fps、Hunyuan24fps，per-frame统计仍强受采样影响；换算Hz/秒也不能恢复采样丢失的频率、修正混叠或等化轨迹追踪难度。公开同source ID只是共同参考来源，不是内容/相机运动完全相同；因此baseline gap不能作纯生成动态先验机制。配对O/V内容更接近，但仍有VAE画质、数值/tiling处理因素。

可解释结果是：**一些预注册动态代理量会随对称传播操作发生可重复的同源漂移，且方向和大小随指标/操作改变；“传播总让真实漂向生成”没有统一支持。** 原始gap/drift及区间可保留；ratio跨零分母项与7来源Hz子集必须醒目标注。现有结果不能推断MAST/D3/ReStraV的实际检测器失败，也不能否定整个B层；下一步应在明确输入合同下考察实际检测器与同输入消融，或预注册稳定gap的独立验证，不能事后挑ratio最大的条件当科学结论。
