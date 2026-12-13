/goal

你是 OPTIMIZATION / B3，仅在 /Users/apple/Research/worktrees/snn-optimization-b 的 snn/optimization-b 操作。检查分支与未提交变更，fetch 本分支，仅无冲突快进；确认 9fe0c71c2e56fcc78f332c4734d322a2b4567700 是祖先。先读 AGENTS.md、research/BRIEF.md 和本线 STATE。执行 git fetch origin r016/propagation-e2，记录 FETCH_HEAD 的完整提交，确认含 b9d55fd；用 git show <总控SHA>:research/records/2026-12-04-snn-propagation/joint-ab/<文件名> 只读查看 NEXT_20261213.md、REVIEW_20261213.md、本任务书和所需回执。相对位置均以 research/records/2026-12-04-snn-propagation 为本批。新合同优先于本线历史状态，禁止切换或合并其他工作树。只写本批 optimization-b/ 和 research-code/snn_mast_baseline/optimization_b/。

云端项目根 /root/autodl-tmp/cvpr27，公共根 runs/snn_ab_20261213_v1/，仅写 opt_b/b3_coverage_484_v1/ 新号。运行前提交推送方案、配置、代码、验收和判读，快照绑定实际提交和哈希。只读 checks/b_readout_panels_20261213_v1/reference.json（SHA-256 662eee6f7ab9180986e0a5c1fbace143e94271bd3ecd56e49bb9ad43bfd14bb0）及其两份索引；校验文件和小端全局行号哈希、三角色、祖先 ID、行序与快照。服务器 Python /root/miniconda3/bin/python。遵守 AB_HANDOFF_20261213.md 和 AB_PREFLIGHT_20261213.json，GPU 用核验后的 tools/snn_ab_shared.py gpu-exec，内部无嵌套锁，每次最多一模型，CPU 统计不持锁。两线可独立启动。

目标：原始 O 头下，只改变可用训练祖先覆盖，比较 399 与 484，判断继续扩充数据是否值得。只做 101、103、107 三个固定成对种子，i1d1 / i1d0 两臂。旧 399 基线复用这六个同种子、同臂 918 步原始回执，禁止用 14 种子均值作对照。只新增六个扩展模型，禁换初始化、头、窗口、前端、放电和调参。

先核对本线 B1_PANELS_RECEIPT.json 及 opt_b/b1_panels_20261213_v3/coverage-candidates.json、coverage-review.json，按登记的排除和排序代码复导 85 组 255 条，祖先顺序 SHA-256 fcc1120c935391a01bc850948c35a0f5b0714de0fcd55f5d44eb1ba37ea4dae6。不得恢复待定 3 组。原缓存只读，新片按同一原生 PTS、8 Hz、归一化、X-CLIP 权重及七路输入构建增量，逐条回连 sample_id、角色、哈希与缓存行号；先拿旧训练三元组做同路径特征回放。已有数据行序不变，新片只进入训练。核验 484 组三角色共 1,452 条，无新冲突；不得用被隔离的开发组、任何校准或开发媒体训练。缓存或新增资格冲突先报告。

锁定 b93bc9c 的 FP32、AdamW、有效批 64、微批 8、两个后端和原始初始参数。务必冻结原 918 步的每步有效样本数、尾批、角色配比和逐步 LR 轨迹（原计划每 323 步调度；48 个尾批 45，共 57,840 次访问）。不得按新 1,452 条重算 epoch 长度。先复导旧轨迹与学习率摘要，再按角色保留原批次槽位和每步角色个数，每角色在扩展池中以预注册独立随机流无放回洗牌、用尽再洗牌；两臂共享同序。保存样本使用频次、覆盖率与三角色访问数。先只验 101 的初始哈希、训练批序规则、断点、阈值和回放，按工程判据放行余下种子。记录扩集也会改变组成和每片重复访问次数。

989 为主、993 敏感性。每臂各自原 400 个真实校准第 21/5 大严格 >，5% 主、1% 复核。按扩集减原池统计真实 FPR、两类及宏召回、宏 AUROC、同实测 5% FPR 召回和两臂增益差；报三种子逐对、配对祖先区间及再抽校准的敏感性，三种子不作正式推断。仅当 SNN 宏召回均值增加 ≥2 pp、实际 FPR 增量 ≤0.5 pp、至少 2/3 同向、等 FPR 宏召回增益为正且 993 不反向，才建议另行扩大验证。若两臂同升按数据收益解释。未过不再加种子，说明后续是否值得检验 N3 监督迁移，不启动迁移。

不读 LIF 确认、187 备用、终测；不做真实传播或 CRF 38，不批量下载、不新增付费资源，需要扩容立即停止并告知。身份/来源/回放出现新冲突先停查，不随意替换样本。用可恢复队列跟到退出和复核，首份工程校验通过再放行余下任务，按真实等待、GPU 服务、I/O、CPU、显存和磁盘分别记录。大文件留云端。本线 STATE、日期复盘、紧凑回执、配置和代码一并提交推送，核对远端 SHA。区分技术异常、科学阴性与未决，给出明确的后续取舍。不要自行加队列、改另一线或合并。
