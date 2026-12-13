/goal

你是 OPTIMIZATION，只负责 B 线：门图读出、数据覆盖与时序主干初始化。在 /Users/apple/Research/worktrees/snn-optimization-b 工作，仅使用 snn/optimization-b，拉取并快进本分支，核对身份。先读 research/BRIEF.md、research/STATE.md、research/records/2026-12-04-snn-propagation/AB_HANDOFF_20261213.md 和本目录 PLAN.md、STATE.md，按合同独立执行并跟进到结项。不依赖另一条线先启动。只写 research/records/2026-12-04-snn-propagation/optimization-b/ 和 research-code/snn_mast_baseline/optimization_b/；云端仅写 runs/snn_ab_20261213_v1/opt_b/ 下独立运行目录，共享原序只通过公共工具生成。

B1：按本线 PLAN.md 比较冻结时序主干上的原头 O、三统计量 G、真实空间分区 S 和等宽随机分区 C。只通过共享原序工具申请训练、校准和开发特征；其余在 CPU 上完成。用训练集拟合及标准化，独立校准后冻结；提交 S−G、S−C、相对 O 及 SNN 与连续模型差中差，按预注册 FPR、召回和区间判据回答是否值得改读出。

B2：并行核验新增训练祖先、多窗口覆盖和可追溯的兼容预训练权重，给出数据规模、窗口、初始化三者中最值得做的一个单变量验证。禁止重训主干、改动 A 的基线、申请置换视图、运行真实传播或另开 GPU 队列。
开跑前推送配置、代码与预注册，首对 101 验收后按冻结清单完成 14 对。首对及结项统计排队与计算时间，按真实并行部分评估扩卡收益。需要扩容立即停止并报告。按本线独立阶段更新 STATE.md、提交并推送 snn/optimization-b，复核远端 SHA。交付紧凑机器回执、分种子及区间表、云端路径、异常和唯一优先建议。阴性可验收；不得改共同基线、全局状态、另一线文件或启动下一轮。
