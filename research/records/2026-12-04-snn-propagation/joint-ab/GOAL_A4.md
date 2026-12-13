/goal

你是 START / A4，仅在 /Users/apple/Research/worktrees/snn-mechanism-a 的 snn/mechanism-a 操作。检查分支与未提交变更，fetch 本分支，仅无冲突快进；确认 3fb6b85be94c9edeea12cb014f29ab602f2a2e23 是祖先。先读 AGENTS.md、research/BRIEF.md 和本线 STATE。执行 git fetch origin r016/propagation-e2，记录 FETCH_HEAD 的完整提交，确认含 b9d55fd；用 git show <总控SHA>:research/records/2026-12-04-snn-propagation/joint-ab/<文件名> 只读查看 NEXT_20261213.md、REVIEW_20261213.md、本任务书和所需回执。相对位置均以 research/records/2026-12-04-snn-propagation 为本批。新合同优先于本线历史状态，禁止切换或合并其他工作树。只写本批 mechanism-a/ 和 research-code/snn_mast_baseline/mechanism_a/。

云端项目根 /root/autodl-tmp/cvpr27，公共根 runs/snn_ab_20261213_v1/，仅写 mech_a/ma4_frozen_199_v1/ 新号。运行前提交推送方案、配置、代码、验收和判读，快照绑定实际提交和哈希。只读 checks/b_readout_panels_20261213_v1/reference.json（SHA-256 662eee6f7ab9180986e0a5c1fbace143e94271bd3ecd56e49bb9ad43bfd14bb0）及其两份索引；校验文件和小端全局行号哈希、三角色、祖先 ID、行序与快照。服务器 Python /root/miniconda3/bin/python。遵守 AB_HANDOFF_20261213.md 和 AB_PREFLIGHT_20261213.json，GPU 用核验后的 tools/snn_ab_shared.py gpu-exec，内部无嵌套锁，每次最多一模型，CPU 统计不持锁。两线可独立启动。

目标：用四臂冻结回放判断输入积分在小扰动下是保护、伤害还是没有明确净效应。只做一次 918 步机制筛选。不要再训模型，不重复 A1、A3 的干净实验。读取 joint-ab/A4_INPUT_CHECK.json 和本线 A3_SUMMARY_20261213.json。按回执重验四臂 14 个配对种子的原始检查点、分数、各自真实校准和 918 步身份。开积分取 runs/r016_overnight_20261213_v1，关积分取 mech_a/ma_integration_996_v1。注意旧 3,000 行与新 2,988 行不同，按 dev_indices 和缓存祖先 ID 映射。

只读 runs/r016_overnight_assay_20261213_v1/seed_replication 的 features.pt 和 delivery.json，核对 SHA；沿特征原序与 989 面板相交并用 993 复核，二者应一致为 199 组 597 条，小端全局行号摘要 ef3cea50e34f047578c25e0541a9509b083e0c505165bbe7aab6e835d8a0bf68。zero、phase_0.125、noise_0.125 三视图，沿用原失败请求回退干净并保留分母，核实主相位各角色 197/199。冻结 FP32/eval 与原预处理，首种子 101 四臂先验零剂量逐片 logit 最大差 ≤1e−5，两个阈值零翻转；其余每臂同验。先查可复用且有逐片身份的原回放，只补缺项。不要读曾留给 LIF 的另一组 200。

主条件 phase_0.125、目标 5%，各自原 400 真实校准第 21 大严格 >，干净与扰动共用阈值。各臂 E=扰动错误率−干净错误率，真实、Hunyuan、Wan 等权；同时拆新增错、纠错、翻转、真实 FPR、两生成器和宏召回变化。离散保护 PD=E(i0d1)−E(i1d1)，连续 PC=E(i0d0)−E(i1d0)，交互 PD−PC。以种子四元组和完整祖先三元组配对重抽 4,000 次，另给重抽校准、逐一去种子、同剂量噪声和 1% 第 5 大复核。预先锁定随机种子。PD 和交互的 95% 下界均 >0、逐一去种子同向且 PD 点估计至少 +0.5 pp，才推荐继续保护机制；镜像负向则定位伤害。若误报与召回明显对冲或重抽校准反向，收窄判断。未通过则停止该微扰分支，不新增剂量。明确开发筛查不等于社媒鲁棒。仅当出现先前未核验的真实任务与首出绑定材料，才用 source_admit.py 盲验一条；无新材料直接记录缺口，不重复清库。

不读 LIF 确认、187 备用、终测；不做真实传播或 CRF 38，不批量下载、不新增付费资源，需要扩容立即停止并告知。身份/来源/回放出现新冲突先停查，不随意替换样本。用可恢复队列跟到退出和复核，首份工程校验通过再放行余下任务，按真实等待、GPU 服务、I/O、CPU、显存和磁盘分别记录。大文件留云端。本线 STATE、日期复盘、紧凑回执、配置和代码一并提交推送，核对远端 SHA。区分技术异常、科学阴性与未决，给出明确的后续取舍。不要自行加队列、改另一线或合并。
