# B baseline独立交叉审查（2026-11-25）

独立读取selection24.json、SUMMARY.json和summarize.py。三臂real/Hunyuan/Wan各24文件、24唯一来源与video_id，三臂来源交集均恰24；本轮没有source lookup覆盖。同一source multiplicity共享真假两侧和处理前后，2000次seed0 bootstrap及AUROC tie=.5定义正确，当前完全配对pilot可用。三seed及生成器分栏，Wan同VAE不计未见迁移正确。该审查不等于原始神经推理独立重跑。

待补：artifact/semantic分支只有AUROC点值与delta，缺CI；mean-score drift缺CI。未来多片/源时lookup键(generator,source_id)会静默覆盖，须先以(generator,video_id)配对，再按source聚类bootstrap，并断言键唯一。不能把24来源pilot写成1%FPR验证。已告知B修复并由其维护自身脚本。
