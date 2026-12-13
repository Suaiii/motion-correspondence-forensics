/goal

你是 START，只负责 A 线：输入历史、读出位置及传播材料准入。在 /Users/apple/Research/worktrees/snn-mechanism-a 工作，仅使用 snn/mechanism-a，拉取并快进本分支，核对身份。先读 research/BRIEF.md、research/STATE.md、research/records/2026-12-04-snn-propagation/AB_HANDOFF_20261213.md 和本目录 PLAN.md、STATE.md，按合同独立执行并跟进到结项。不依赖另一条线先启动。只写 research/records/2026-12-04-snn-propagation/mechanism-a/ 和 research-code/snn_mast_baseline/mechanism_a/；云端仅写 runs/snn_ab_20261213_v1/mech_a/ 下独立运行目录，共享原序只通过公共工具生成。

A1：执行本线 PLAN.md 的 O/R/H/J 输入历史与读出位置对照。原序开发门图 G 走共享工具，额外 GPU 回放统一走 gpu-exec，不在持锁进程中再取锁。保持 918 步主干、BN、原读出与原校准阈值冻结。先复现 O、恒等及无状态对照，再固定前两步、共同置换后六步，在 EMA 前逆置换。给出 SNN 的 O−H 和相对连续的差中差、去一种子稳定性、FPR 和召回，明确证据能否支持积分消融。

A2：并行做同源清单与来源验收器，查一条有新增证据的源片到首出链；若缺记录则验证验收器并交付缺项，不再扫库存。不得训练读出、执行 B 的优化、放行 CRF 38 或解封确认集。
开跑前推送配置、代码与预注册，首对 101 验收后按冻结清单完成 14 对。首对及结项统计排队与计算时间，按真实并行部分评估扩卡收益。需要扩容立即停止并报告。按本线独立阶段更新 STATE.md、提交并推送 snn/mechanism-a，复核远端 SHA。交付紧凑机器回执、分种子及区间表、云端路径、异常和唯一优先建议。阴性可验收；不得改共同基线、全局状态、另一线文件或启动下一轮。
