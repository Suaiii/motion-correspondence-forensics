/goal

你是 OPTIMIZATION，只负责 B1 v3。总控已经处置 v2 的两类冲突，明确放行 989 组主分析和 993 组敏感性对照。目标是在 A3 训练期间独立完成 14 对冻结模型的 O/G/S/C 读出实验，并判断空间读出值不值得替换原头。不要重启旧 v2、重复整库筛查或等待 A 结项。

在 /Users/apple/Research/worktrees/snn-optimization-b 核对 snn/optimization-b、本地状态与远端，只允许本分支无冲突快进；确认 3c6ca521aff7c8a3980618adeb8469fe462f6d80 是祖先。先读 AGENTS.md、research/BRIEF.md 和本线 STATE、PREREGISTRATION_DEV996_20261213.md、REVIEW_DEV996_20261213.md。运行 git fetch origin r016/propagation-e2，记录 git rev-parse FETCH_HEAD 返回的完整总控 SHA，确认 a9c8ecc69d53c1c3793c278608b30110785887c6 是其祖先。用 git show <总控SHA>:research/records/2026-12-04-snn-propagation/<文件名> 只读取得 B_HANDOFF_REVIEW_20261213.md、B_READOUT_PROTOCOL_20261213.md、B_READOUT_PANELS_20261213.json、B_READOUT_REFERENCE_20261213.json 和 AB_HANDOFF_20261213.md。本任务书和新分母覆盖旧 DEV996 口径。只改本批 optimization-b/ 和 research-code/snn_mast_baseline/optimization_b/。运行前将 v3 计划、配置、判断线、脚本先提交推送；快照和回执绑定提交与哈希。

1. 云端从 /root/autodl-tmp/cvpr27 执行，公共根 runs/snn_ab_20261213_v1/。只读 checks/b_readout_panels_20261213_v1/，核实 reference.json SHA-256 662eee6f7ab9180986e0a5c1fbace143e94271bd3ecd56e49bb9ad43bfd14bb0，核对其中 dev989_indices.npy、dev993_indices.npy 的文件哈希及小端 int64 行号摘要。用 v2 已封签的候选和缓存按 sample_id 独立复导，确认 989 ⊂ 993 ⊂ 996、每组真实/Hunyuan/Wan 三条。已知 6 对确认与 9 对待定按规则处置完毕，不再触发旧停机。实际新冲突或身份不符保留证据并暂停受影响比较，不自行改变分母。

2. 新号 opt_b/b1_panels_20261213_v3。冻结 14 对 918 步 i1d1/i1d0，训练 399 组、校准 400 条不变。先复核并复用已发布开发 28、训练 5、校准 4 份特征；缺项只通过校验后的 tools/snn_ab_shared.py original 逐项获取，单层公共锁，不抢占、不停 A、不外套锁。先做 101 的 CPU 映射和头验收，能复用的 101/103 旧产物必须验证来源、全量索引、拟合参数、梯度、原分数和阈值；107 只认完整发布件。缺项时可重算廉价 CPU 探针。每模型先按原序验证原头，再按祖先 ID 映射到每角色的分数轴，不能截取前 N 条或把全局行号直接用在分数轴。101 工程通过再跑其余 13 对，不以效果决定是否继续。原头 14 对在两份新分母上的 1%/5% FPR、分生成器及宏召回、宏 AUROC 均需与总控对应值误差 ≤1e−12。

3. 复用 65bc0fd 锁定的读出、掩码、FP64 逻辑回归及收敛门槛。O 原头，G 每步均值/最大值/总体标准差，S 在 G 上加真实 2×2 象限，C 在 G 上加等宽随机四分区。仅训练拟合，各头独立校准，第 21/5 大且严格大于；同一组分数两次切片，不重新拟合、不调阈值。沿用种子 23122026，两个分母分别用 4,000 次成对种子、祖先整组重抽，主区间同时重抽校准，另列固定阈值区间、逐一去种子、两生成器、两臂差中差。5% 为主、1% 为复核。主看 989 的 SNN：S−G 和 S−C 宏召回下界都 >0，两个实际 FPR 增量上界均 ≤0.5 pp；S−O 点估计召回不下降且 FPR 增量 ≤0.5 pp 才建议替换。993 只查方向稳定性，不能救回主分析失败。报告 S−O 及 G−O、C−O；两臂都改善不归为脉冲独有收益。

4. 若 B1 科学门槛未过，仅对现有 88 个训练候选做跨池与候选内近重复、原生 PTS 和精确 8 Hz 首窗归一化资格交集，交付真实可增组数和排除原因。不得把技术未完成当阴性。若通过，给出单变量结构验证建议，不启动重训。禁止改主干、访问 187 备用或 LIF 确认、另开传播、扩集训练或付费下载。需要扩容立即停并告知。用可恢复队列跟到验收，GPU 排队、服务、命中、CPU、I/O 分开计时。大文件留云端。交付一张四头表、判读、分支 STATE、带日期复盘、紧凑回执、配置和代码，提交推送本分支并核对远端 SHA。结项明确是否保留空间读出、额外维度能否解释增益、下一项只改什么。不自动合并或派发后续任务。
