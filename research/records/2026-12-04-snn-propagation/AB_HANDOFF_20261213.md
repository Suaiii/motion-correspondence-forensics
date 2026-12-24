# A / B 独立交接合同 · 2026-12-13

**2026-12-17 · A-R3 与 B7 已结项。** [复盘](joint-ab/REVIEW_AR3_B7_20261217.md) · [检测统计](joint-ab/TRANSFER_OPERATING_POINTS_20261217.csv) · [独立复核](joint-ab/AR3_B7_REPLAY_20261217.json) · 下一轮提案（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/NEXT_20261217.md`）。未新增模型成绩。独立来源不足，N3 迁移仍暂停。保留 B4 D 原头 O。

START · A-R4（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_AR4.md`） 检验相邻帧的局部响应能否补回漏检。OPTIMIZATION · B8（历史 `40ca274:research/records/2026-12-04-snn-propagation/joint-ab/GOAL_B8.md`） 修复检索并核验原生产路径。两份任务书待手动发起。沿用下文的分支、私有写入范围、单卡锁及封存约束。A 只回放 B4 D 的 612 步模型。B 只核查输入和检索，互不依赖。旧 918 步原序命令不适用于本轮。

保留分支、写入范围、公共锁和封存约束。各自核对总控完整 SHA，正式执行前提交本轮方案与代码。禁止写对方目录或引用未完成产物。[A-R1 与 B5 复核](joint-ab/REVIEW_AR1_B5_20261215.md) · [A-R2 任务书](joint-ab/GOAL_AR2.md) · [B6 任务书](joint-ab/GOAL_B6.md) · [共同输入](joint-ab/ROUND_TRANSFER_20261215.json)。以下旧任务、分母与原序命令只供追溯。

**2026-12-13 B1 v3 原协议（已执行）。** [B 线总汇](B_HANDOFF_REVIEW_20261213.md) · B1 v3 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_B1_READOUT_V3.md`） · [冻结参考值](B_READOUT_REFERENCE_20261213.json)。B 主分析 989、敏感性 993；A3 按原合同继续，跨线对照另用同一索引计分。下列为此前记录。

**2026-12-13 第二轮原合同（B 已由 v3 更新）。** [总控复核](AB_REVIEW_DEV996_20261213.md) · A3 积分消融 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_A3_DEV996.md`） · B1 读出恢复 Goal（历史 `40ca274:research/records/2026-12-04-snn-propagation/GOAL_B1_DEV996.md`）。统一使用[冻结 996 组](DEV996_PROTOCOL_20261213.md)，旧 1,000 组只用于回放。A 只补训关积分的匹配臂；B 先查近重复并以新号恢复 14 对读出。原分支权限、单卡锁与封存边界沿用。

**首轮交接原文，第二轮按上方任务书执行。** 共同协议基于 0368e80；冻结训练 b93bc9c、过夜结项 2f107a7。总控维护 r016/propagation-e2 的全局状态、共同工具和复核，两个任务可任意顺序手动启动。Agent 不相互派单、互相改分支或等待对方完工。

| 负责人 | 分支与本机工作树入口 | 能写的仓库目录 | 云端私有目录 | 唯一任务书 |
|---|---|---|---|---|
| START / A | snn/mechanism-a，~/Research/worktrees/snn-mechanism-a | 本批 mechanism-a/、research-code/snn_mast_baseline/mechanism_a/ | mech_a/ | 首轮 A 任务书（历史 `40ca274:research/records/2026-12-04-snn-propagation/mechanism-a/GOAL.md`） |
| OPTIMIZATION / B | snn/optimization-b，~/Research/worktrees/snn-optimization-b | 本批 optimization-b/、research-code/snn_mast_baseline/optimization_b/ | opt_b/ | 首轮 B 任务书（历史 `40ca274:research/records/2026-12-04-snn-propagation/optimization-b/GOAL.md`） |

每条线的 PLAN.md、STATE.md、配置、判读和回执写入本批对应子目录；本轮各线以其 STATE.md 履行阶段更新义务。共同状态、总计划、原基线脚本、另一线的文件全程只读。开跑前核对 git branch --show-current 和 git status，fetch 自己的分支，仅允许无冲突快进；不得 reset、强推或切换另一工作树。每阶段仅提交自己的文件，推送本分支并验证远端 SHA。运行前先提交计划、配置、脚本与判读规则，记录实际 SHA 和所有版本差异。异常需另立运行号，结果不理想也必须交付。所有涉及指标的结果均为开发性，不是终测。不得自动合并或启动下一轮。

## 一张卡，两条独立任务

云端项目根 /root/autodl-tmp/cvpr27，下文命令从根运行。用本机已有的项目认证配置；不向工作树复制任何凭据。公共工作区 runs/snn_ab_20261213_v1/ 已建，含 mech_a、opt_b、shared、tools 与 checks。每个私有目录下按运行号放代码快照、日志和产物。共享原序工具 [snn_ab_shared.py](../../../research-code/snn_mast_baseline/snn_ab_shared.py) 已部署在 tools，执行前必须与 [预检摘要](AB_PREFLIGHT_20261213.json) 和工作树字节哈希核对。两条线共用同一版本。若文件身份、祖先隔离或回放异常，暂停受影响部分并报总控，不覆盖公共文件，不擅自降精度或放宽门槛。若需扩容立即停止并报告；不付费、不批量下载、不改公共环境。

~~~sh
# 不套外部锁；SLURM、tmux 等会话也从云端项目根调用。每条命令是一次独立进程。
/root/miniconda3/bin/python runs/snn_ab_20261213_v1/tools/snn_ab_shared.py original 101 i1d1 development_test
/root/miniconda3/bin/python runs/snn_ab_20261213_v1/tools/snn_ab_shared.py original 101 i1d0 calibration
# A 专有的回放脚本：用实际运行目录替换占位路径，脚本内部不要重复拿锁。
/root/miniconda3/bin/python runs/snn_ab_20261213_v1/tools/snn_ab_shared.py gpu-exec -- /root/miniconda3/bin/python <A回放脚本> <参数>
~~~

1. 仅原序命令可写 shared。传入登记种子、i1d1 或 i1d0 及 train / calibration / development_test。A 只申请开发原序；B 申请全部三划分。先来者计算，另一方校验后复用；原序命令串行调用，一次一个模型一个划分。共享数据仅含原干净视图，不能载入 LIF 确认视图、其干预清单或 187 个备用祖先。A 使用旧干净开发 1,000 组的原合同，不扩展到任何封存用途。
2. 以 stdout 最后一行 JSON 的 path 为准。目录含 ready.json 和 features.npz，消费前复核 key、sha256、indices 与冻结缓存行序，加载禁用 pickle。indices 为全缓存行号；logits 为原头；G 为 [N,8,3] 均值、最大值、总体标准差；quadrants、control 各 [N,8,4]，前者按左上、右上、左下、右下，后者用 mask [4,49] 固定随机分区。训练原头没有封存逐条参照，不能将空的 max_abs_delta 当通过；开发与校准需最大差 ≤1e-5、1% 和 5% 判决零差。首对先验证分母、形状、复用、原始分数与阈值，再扩展。不得读取未发布的临时目录。
3. 工具阻塞等待旧 gpu.lock，原序另有逐文件写锁和原子发布，GPU 只使用首张卡。A 的置换和软件控制等额外 GPU 任务都通过 gpu-exec，无内层锁、禁止脱离前台子任务；每次最多一对种子，退出即让卡。不在持卡进程内再调 original；不持锁等别的任务或做 CPU 统计。B 的小头、清单审核和两边重采样使用 CPU，限制线程，避免同时密集解码。逐对记录排队、I/O、GPU 和 CPU 时间、显存、磁盘、回执及退出码；用可断线恢复的独立队列，不能启动后即结束。不自动启用第二张卡。
4. 报告区分共享生成和命中时间，不能重复计算 GPU 工时。每条线只把紧凑证据、运行 ID、哈希、代码与结论提交 GitHub。原始媒体、分数、特征和权重只留云端。首轮无全模型训练、终测、真实传播或新结构发布。无新增来源只影响 A2，不阻断 A1 或 B。B 的阴性也不改变 A 的基线。

## 工程预检与边界

预检核对 28 个 918 步权重及分数、缓存和训练源码；在独立临时目录回放种子 101 两臂各 400 条校准，分数差为零、阈值无翻转、重复调用命中。检验并发写者、异常重试、损坏文件拒绝、旧锁争用、exec 持锁和退出释放。临时数据已删除，预检时两线正式结果尚未生成；这些检查不替代每条线的首对验收。现有 NumPy / PyTorch 可用，没有 SciPy 或 sklearn，B 使用双精度 CPU 实现并做收敛和数值检查。
