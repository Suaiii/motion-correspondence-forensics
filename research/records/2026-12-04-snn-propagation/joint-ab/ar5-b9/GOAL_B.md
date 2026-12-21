/goal

你负责 OPTIMIZATION 的 B9。按本目录 PLAN.md 和 ROUND.json 独立完成困难真片排序训练。回答在固定 B4 D 时序结构和样本访问下，直接优化高分真片与假片的排序，能否提高低误报区域的跨生成器召回，并超过等量随机真片排序。无需等待 A、B8 人工盲审或 N3 准入。

本轮目录为 research/records/2026-12-04-snn-propagation/joint-ab/ar5-b9。从本线工作树核对 git status 与分支 snn/optimization-b，git fetch origin master snn/optimization-b。使用包含本任务书的总控发布提交并固化完整 SHA。若本线落后且干净，仅做 git merge --ff-only 到该提交，已包含则跳过。禁止覆盖未提交工作、非快进合并和强推。先读根与 research 的 AGENTS、BRIEF、STATE 以及本轮 README.md、PLAN.md、ROUND.json。

只用 ~/Research/worktrees/snn-optimization-b 的 snn/optimization-b。仅写 research/records/2026-12-04-snn-propagation/optimization-b/ 和 research-code/snn_mast_baseline/optimization_b/。云端仅写 runs/snn_ab_20261213_v1/opt_b/b9_tail_v1/ 或本线新版本。B4 与公共模型只读。固定七通道、原格积分、阈值、放电、八块和原头 O。禁止引入 A 的运动记忆、统计教师、额外训练视图、N3 权重、真实中心或调参搜索。

1. 先提交并推送本线方案、控制、随机规则、配置、代码、单测和判读规则。核实远端 SHA 后运行。复用并验证已存 12 个 B4 D BCE 端点。沿用 B4 微批顺序与初始化，新增 hard 和 random 两组各 3 种子 × H/W × 两臂，共 24 个端点。每个方向只训练本方向的 399 真与 399 假。
2. 按完整优化步的有效批（64 或 45）选训练真片，不能在微批 8 中各自选。令 k=ceil(0.05×当前有效批真片数)。hard 取当前步假类 logit 最高的 k 个真实样本，选择索引不传梯度，同分按预先冻结的位置顺序处理。random 按独立确定性 RNG 对同批真片位置无放回均匀取 k 个，两臂共用同一随机位置表，不改变原训练随机流。两种条件均与该步全部假片做笛卡尔积，均匀取对均值。固定 L = 全有效批原 BCE 均值 + 0.25 × mean_pairs softplus(real_logit − fake_logit)。被选真片和假片 logit 均保留梯度。该方法只近似关注训练批的高分尾部，不等同精确优化 5% FPR。不得用校准、开发或未见生成器挖难例。
3. 保持 microbatch=8 和 B4 的训练态 BN。若显存不足以保留整个有效批的计算图，先按同一微批序列无梯度取 logit，恢复 BN 缓冲与 RNG，在完整 logit 上求排序梯度，再按原微批重放并传回等价梯度。确保前后 logit、选择、损失、梯度、BN 更新次数和断点复现通过合成检查。random 与 hard 使用相同计算路径。额外前向次数及耗时另记，不伪装成与 D 计算成本相同。验证 λ=0 能恢复原更新、标签反转负例、尾批、同分、无选中真片的微批以及随机表续跑。
4. 软件门通过后跑 101，再完成 103、107。禁止按首种子表现提前选臂。主检验 hard−D，同时检验 hard−random 及 random−D。逐方向记录硬真片重复集中度、真片新增误报与纠正、假片找回与新增漏检、校准敏感性、等 FPR 收益和两臂增益差。过共同门且胜随机才值得复验困难选择。仅随机同样有效时保留普通排序解释。
5. 用公共 gpu-exec 串行逐模型运行，需扩容立即停并告知用户。监控至退出，用独立代码复算主指标。更新本线 STATE.md、复盘、配置、回执及只读复算命令。只提交并推送本线，核实远端 SHA。最终回报运行号、完成数、主结果、是否值得复验及唯一下一建议。不得自动继续 B8 或新建 Goal。
