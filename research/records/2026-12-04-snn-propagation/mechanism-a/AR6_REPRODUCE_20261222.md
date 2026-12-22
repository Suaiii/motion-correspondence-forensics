# A-R6 运行身份、独立复算与表格说明

## 锁定输入

只读总控 `916fd3791df84fb1eb3bc66b6c392f1ad0b9bfe7`。同目录的 `PLAN.md`、`ROUND.json`、`GOAL_A.md` 三份文件哈希和 A 线合同内容在[配置](AR6_CONFIG_20261222.json)。从 `22270f12f7aa78da510dd8fc15e5e2709aea3395` 起步，远端确认后的运行提交为 `ba110a59c777e023e2394aa3d7ffff40310341b4`。本线没有合并总控。运行版本和结项文档版本分开。

|身份|SHA-256|
|---|---|
|上传包 `bundle.tar`|`15622edd4c992b64c2a38952c20b77bbf479e662a8e59d3167bf7305077e93a0`|
|运行快照 `code.tar`|`9f7bfcd1814b749c2bc7a303183b3dcbaaa968d0abe6cc8b6bb8f9d879934895`|
|总控原文 `control.tar`|`c9e87bca630f1e8ddd470704e9ae4f11889cb638bd74ad9cde4a9c9e95d62453`|
|A-R6 配置|`bc9c6e3b1acd34048f7f9956969a39cd19a3eec96335e035e60cddf7e4d4f0d4`|
|A-R5 v2 回执|`42a970e44a403f448ded6118128bc636a5cc676d691c1a9ed245db8441cb4dae`|
|B4 D 参照|`07980546a8b8d686af03c25f118ca42e2b5f018bb72bdc82288cc37323b3f97e`|

[私有快照脚本](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_snapshot.py)只打包已核实远端的运行提交与指定总控原文。每次启动读取 Git 归档头并与解包后的每个文件逐字节比对。云端项目根下的旧输入为 `runs/snn_ab_20261213_v1/mech_a/ar5_transport_v2` 与 `runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1`。原始媒体身份经资格台账、七通道缓存、视图及 A-R5 回执中的摘要核对，0A 未重新解码视频或搜索新位置。所有字段、逐片分数、诊断和身份文件保留在云端。

## 云端只读复算

在服务器项目根执行以下命令。无需锁，不启动队列，不写入原结果。`ar6_verify.py` 从全局行号、旧分数及云端分片重新建表，逐项比对已经封签的 CSV，标准输出只有汇总。`cross` 复算已训练 aligned−D，`frozen` 复算八条件。两条命令可各自独立执行。

```sh
cd /root/autodl-tmp/cvpr27
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/root/miniconda3/bin/python
rev=ba110a59c777e023e2394aa3d7ffff40310341b4
r=runs/snn_ab_20261213_v1/mech_a/ar6_state_v1/$rev
k=$r/code/research-code/snn_mast_baseline/mechanism_a
cat "$r/exit.json"
sha256sum "$r/export/receipt.json" "$r/code.tar" "$r/control.tar"
"$py" -B "$k/ar6_verify.py" cross
"$py" -B "$k/ar6_verify.py" frozen
```

[独立实现](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_verify.py)不导入[主统计](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_stats.py)。两路分别用降序分组和升序累计质量定阈值，用合并正负分数的同分块和真实侧经验分布算 AUROC。误报匹配只在开发面板逐抽估计。目标为 `n/20`，高于边界的全计，等于边界的一整组按剩余误报质量比例计。两路都使用 NumPy `default_rng(5107103)` 连续流，989 后 993，依次生成祖先、校准、种子 4,000 行多项权重。同一祖先的三元组、同种子双方向、两臂和所有条件共享抽样。区间取 2.5% 和 97.5% 分位。复算继承 A-R5 独立分位与一致性函数，重写了本轮阈值来源、分组、层级、去重和门槛核对。应得到 `status=pass`、`result_sha256` 与[云端回执](ar6/receipt.json)对应，整数完全一致，统计差 ≤1e−12。运行时长和余盘会变化。这是同一团队的独立代码路径，正式外部科学复核仍由总控负责。

正式运行在北京时间 12 月 22 日 23:16:56 至 23:39:04 完成，`exit.json` 为 `complete`，退出 0。正式回执 SHA-256 为 `d1cf122b3647a2a502a72defe6fbf195eb495d149f20982adeb2bf77364cebf1`。随后额外的前台复算遇到 SSH 登录助手输出等待超时，客户端退出 124。已确认进程结束、原结果未变。改为同目录内脱离终端执行上述两条只读命令，12 月 23 日北京时间再次完成。两份输出除耗时和余盘外与原复算一致，前后回执哈希相同。见[重跑 0A](ar6/recheck-1/cross.json)、[重跑冻结](ar6/recheck-1/frozen.json)、[摘要与退出状态](ar6/recheck-1/log)。重复核验不累加样本和检验数量。

## 本地核验

以下从本线仓库根执行。前两条使用 Python 标准库验证回传数据、逐层交换和图形。最后一条使用含 PyTorch 与 NumPy 的项目解释器，仅运行合成测试。

```sh
k=research-code/snn_mast_baseline/mechanism_a
r=research/records/2026-12-04-snn-propagation/mechanism-a
python3 -B "$k/ar6_closeout.py"
python3 -B "$k/ar6_plot.py" | diff -u "$r/AR6_EFFECTS_20261222.svg" -
PYTHONPATH="$k/.." python3 -B "$k/test_ar6.py" -v
```

本地与云端合成均验两臂递推、标量参照、置换还原、空间负例、重复计数、损坏行号、阈值同分、重抽、错误交换和晋级门。首次本地合成中 64 位整数权重无法安全转为 32 位累加，预注册提交前已改用 64 位累加并重测。原数据未用于开发合成测试。

## 执行与恢复

[CPU 准入](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_audit.py)重建训练行顺序，仅用固定随机流，不调用优化器。[执行入口](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_run.py)用独占的本轮进程锁。CPU 进程隐藏 GPU，冻结前向命令只由公共 `gpu-exec` 包裹，每模型结束释放。`admission0.json` 记录 0A 主实现与复算的封签，`admission101.json` 记录 101 四端点工程准入，`admission12.json` 固定全矩阵。历史队列不参与运行。

[推理入口](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_replay.py)验证继承的公共锁、检查点与初始化身份。原 `p08_learning.score` 按 400 校准和 2,979 开发分开，先验原 T0 分数与双阈值。随后每个微批的带诊断 T0 须与原实现逐位一致。首个校准及开发微批另验恒等、原生关积分、置换逆转、延迟和真实字段读取。错行负例涵盖反转、漏行、重复、整体平移。全部零位移行的空间条件与 T0 对照到各层和 logit。`eval()`、FP32、微批 8、无梯度，结束核 BN 缓冲和全模型状态。每端点每 16 个微批或尾部原子写一份诊断片，带行号和 SHA-256。中断可从本轮已完成的模型封签继续，未完成模型从头重放，旧日志保留。结项后不需要恢复命令。

## 表格字典

- [位置总表](ar6/support.csv)及[分步表](ar6/support_steps.csv)的 `source` 为训练方向，真实样本与位置场按方向展示，不跨方向叠加分母。`low` 为 1–11 个非零接收格次，`high` 为 12–1176。`repeated_p` 为首次以后同格的再次命中次数，`p_repeated_cells` 为至少命中两步的格数。`aligned_unique_q` 为片内历史读取格去重数，`aligned_unique_pair` 为片内位置对去重数。
- [跨权重](AR6_0A_20261222.md)使用 `cross_` 表，冻结同权重使用 `frozen_` 表。`source=H` 表示 H→W，`source=W` 表示 W→H。`i1d1` 是 SNN，`i1d0` 是匹配连续。`excess` 为 SNN 差减连续差。`macro` 等权合并方向，`auroc|macro` 在每个端点中等权合并两种假片对同组真片的 AUROC。
- [逐端点](ar6/frozen_endpoints.csv)、[绝对指标及区间](ar6/frozen_levels.csv)、[配对差及区间](ar6/frozen_contrasts.csv)的率与差以比例存储。乘 100 得百分数或百分点。`fixed` 使用冻结阈值，`recalibrated` 表示每次重抽使用共享校准权重重取各模型 T0 阈值，点估计与冻结阈值相同。`equal5` 是开发真片实测误报 5% 下的插值诊断。`s101` 等为单种子，`omit101` 等为去掉该种子的均值。
- [判决交换及覆盖](ar6/frozen_exchanges.csv)以右项为起点、左项为终点。`left/right` 为判假次数，`gain/loss` 为新增 / 取消判假。真片对应新增 / 纠正误报，假片对应找回 / 新漏。`logit` 为分差，`margin` 为相对各自适用阈值的裕量差，`abs_` 先取绝对值再平均。`changed` 为非零分差次数。[去重祖先](ar6/frozen_ancestors.csv)中 `g_j/l_j` 是同一个祖先有 j 次相应转移的频数，双方向 `both` 合并时以共同祖先去重，两方向未见假片并非同一视频。
- [逐片诊断实现](../../../../research-code/snn_mast_baseline/mechanism_a/ar6_trace.py)在池化前取绝对差。`step` 是逐时刻有符号均值，`mad` 是逐元素平均绝对差，`end` 是投影与最终 logit 差。`T1_restore` 的内部时间诊断也逆置换回原片时刻。`T1_head` 复用 T0 的门图和统计，置换之后的统计另称 `head_*`。`u` 只反馈下一步。EMA 和门三统计分别投影，二者并行。
- [逐层表](ar6/layers.csv)和[逐种子表](ar6/layers_by_seed.csv)按 989 面板、每方向、真假角色和臂统计有任意 FP32 差异的片次。`first/last` 是观测序列中首个和末个有差异的环节，`enter/leave` 是与前一观察点相比从零变非零或反向的次数。`x` 和历史是同一积分的两个输入。复位后 `u`、三统计的各分量、EMA 与 1% 决策另列，不强行排成单链。数值差只描述响应，不能定位丢失了何种取证信息。
- [逐步差异](ar6/steps.csv)列时刻 0–7 的触达片次及幅度。[活动表](ar6/activity.csv)中 `v0` 至 `v7` 对 `mlp` 依次表示八块残差 MLP 分支输出的平均绝对值，其余行表示八个时间步。输入 `v` 为复位前膜电位，`u` 为软复位后状态。连续激活不解释为放电。
