# A-R7 复算与证据索引 · 2026-12-23 UTC

## 版本与边界

总控 `151cd322c7edc9abed5c95cf570160facaccfff6`，父提交 `e6f7dc5744b6fd3fb5f30ad05caa3dc9717aa85c`，A 线基点 `3f28d309ba725f9f45c61d3a8f8a1224bef4c7b4`。`snn/mechanism-a` 普通推送到 `f8d4f70d1e0be7bccd0e04389d7fa2a57ad5ac37` 后以 `git ls-remote` 核对，再由[快照程序](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_snapshot.py)从该提交和指定 release 各取一次 `git archive`。运行目录按完整执行 SHA 隔离，结项提交另报。未合入总控。验收记录见[合成测试](AR7_SYNTHETIC_20261223.md)。

|对象|SHA-256|
|---|---|
|上传包 `bundle.tar`|`c1cd97fa6f5719b1fe408c6fb71267ab31a235087a1ac9f28908b2720b90d35c`|
|执行代码 `code.tar`|`25a74950dfd8da1ea31a2e8b8addbacc224c4c50ec66b1c05c8907e88b3c7f85`|
|总控原文 `control.tar`|`61b0ad48cbc1dbf6e71a4e3e15595a7bc8ff1e1abd397c3eabe9828bf561fafc`|
|[A-R7 配置](AR7_CONFIG_20261223.json)|`e4bb6c138dd084e7fad8683f40fd4ed3fa491564d9f24fe722882a0bf3c36d4f`|
|[A-R6 回执](ar6/receipt.json)|`d1cf122b3647a2a502a72defe6fbf195eb495d149f20982adeb2bf77364cebf1`|
|[B4 D 封签](../joint-ab/ar5-b9/B4_D_REFERENCE.json)|`07980546a8b8d686af03c25f118ca42e2b5f018bb72bdc82288cc37323b3f97e`|

按本批交接，在仓库根读取对应原文。`research/STATE.md` 取发布版本，只更新 A 线 STATE（历史 `40ca274:research/records/2026-12-04-snn-propagation/mechanism-a/STATE.md`）。

```sh
release=151cd322c7edc9abed5c95cf570160facaccfff6
joint=research/records/2026-12-04-snn-propagation/joint-ab
git merge-base --is-ancestor "$release" origin/master
for f in ar7-b11/GOAL_A.md ar7-b11/PLAN.md ar7-b11/ROUND.json ar6-b10/PLAN.md ar6-b10/REVIEW_20261223.md
do
  git show "${release}:$joint/$f"
done
```

## 在原服务器只读复算

下列 CPU 命令从完整逐片记录重建表格并验算，不需 GPU，不启队列。逐片身份、权重、各步诊断和 NPZ 留在服务器，Git 只保存汇总、回执及代码。

```sh
cd /root/autodl-tmp/cvpr27
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/root/miniconda3/bin/python
rev=f8d4f70d1e0be7bccd0e04389d7fa2a57ad5ac37
r=runs/snn_ab_20261213_v1/mech_a/ar7_prefix_v1/$rev
k=$r/code/research-code/snn_mast_baseline/mechanism_a
export TMPDIR="$r/tmp"
cat "$r/exit.json"
sha256sum "$r/export/receipt.json" "$r/signal.json" "$r/stats.json" "$r/code.tar" "$r/control.tar"
"$py" -B "$k/ar7_verify.py" stats
```

[独立代码](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_verify.py)根据全局行号重新装配校准和开发数据，核对归档、权重、336 个分片和 T0，重新生成配对重抽。独立统计使用 A-R6 的独立核验函数及 A-R5 的升序累计质量、真实侧经验分布算法。主实现使用降序同分组和合并正负同分块。两路都对开发真片实测 5% 逐抽取边界，同分组只计达到 `n/20` 所需的比例。AUROC 半计同分。严格正负筛查在点值上另算有理数。两路均从 `default_rng(5107103)` 起，989 后 993，祖先、400 校准、3 个种子顺次各生成 4,000 行等概率多项权重，跨条件、方向、臂共享。祖先排序按 ID，每组三元组整体抽样。完整区间以整种子为块，单种子和去一结果的条件区间固定其余种子、重用前两种抽样权重。均取 2.5% 与 97.5% 分位数。

[独立信号复算](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_check_signal.py)重新计算门图范围、触达与元素改变量，逐项核对输入、融合、8 块、门图及最终的变化。它先在双精度下按原权重递推 EMA 并计算两路线性投影，再以 24 个单位输入恢复各步贡献。[主重建](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_head.py)直接展开 EMA 下三角矩阵。投影和分类器偏置合并计入截距。两者以实际 FP32 头输出为锚，重建容差 `1e−5`，两程序间统计容差 `1e−12`，整数严格相同。代码路径独立，正式独立科学复核交总控。

## 运行和恢复语义

[CPU 准入](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_inputs.py)校对 A-R6 分片、B4 D、原始七通道缓存、资格台账、训练顺序及跨划分身份。只读既有资料，没有重解码或反向更新。[运行入口](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_run.py)用本线进程锁避免重复发起。GPU 工人仅能从项目根经公共 `snn_ab_shared.py gpu-exec` 启动，每模型结束释放。[推理](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_replay.py)核对继承锁及可见设备，再加载一个冻结 D。每模型先用 `p08_learning.score` 在校准与开发分开做原路验收。然后逐批比较带观测的 T0 和原路。首校准和开发微批逐目标步用朴素循环重验。所有批次检查投影输入、未动步状态和激活以及 Nlate 门统计与拼接等价，每 16 微批或尾部原子写一片，结束核权重和 BN。

`admission101.json` 只在种子 101 四端点工程检查全部通过后落盘，`admission12.json` 绑定全矩阵。若运行中断，可由同一版本复核完整模型、重做未完成模型，保留历次日志。工程修复须新 SHA。CPU 隐藏 GPU。[信号程序](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_signal.py)只打开分片中的 `rows/gates/dose/mad`，先写出三张信号表与 `signal.json`。头重建、[性能与判据](../../../../research-code/snn_mast_baseline/mechanism_a/ar7_stats.py)、独立核验随后执行，每级核对前级哈希。没有按结果重选条件或端点。

## 实测回执

[云端正式回执](ar7/receipt.json)与[退出状态](ar7/exit.json)均为完成、退出 0。北京时间 2026-12-24 00:53:04 至 01:06:28，12 次 GPU 锁合计等待 0.92 秒。扣除等待后，GPU 工人墙钟合计 680.63 秒，含载入、T0 验收与流式写出。单次含等待 52.33–61.19 秒。四条件诊断阶段平均 319.73 条件片次/秒。CPU 阶段合计 121.74 秒。GPU 峰值分配 505.72 MiB，子进程最大常驻内存 1,372.07 MiB。模型诊断与读出分解合计 116.58 MiB，阶段边界最少余盘 65.96 GiB。未触发恢复。云端 PyTorch 2.8.0+cu128，NumPy 2.3.2，Python 3.12.3。

|证据|SHA-256|
|---|---|
|`signal.json`，先于读出与统计|`5841661a19380b1d83fbb369d4b189ccb1b2986596b3ae65bf4bebb569b6c409`|
|`stats.json`|`998662f4f0181ee29c39ad7e109c9c111b59a16e23976655b490c5e389552a8a`|
|`export/receipt.json`|`5126975594a96a33e4058711a98e96d9c02e51f5b0f7ce2ab4b8644c2e2f2221`|
|`recheck/recheck.json`|`46df9ecee9701d3e2319ab7e160987022f13ce5c7f79d07c9d39e6f4a1d1e1da`|

[再次 CPU 复算](ar7/recheck.json)于北京时间 01:08:08 结束，除耗时外与首次独立程序输出完全相同。[执行前后摘要与退出码](ar7/recheck_seal.json)核实正式回执未改变。两次均核 585,690 个整数和 3,028,440 个数值，最大差 `2.22e−15`，重建 162,192 个分数最大误差 `7.385e−7`。复算不会增加样本量。

## 仓库内复核

从仓库根执行，前四项只用 Python 标准库。先检查回执、额外一次只读复算、10 个导出表的哈希与行数，再核 B4 D 两面板 120 个参考点、阈值、逐模型与聚合差、删种子、差中差、去重、门范围和逐层变化守恒。后两项用含 PyTorch 和 NumPy 的 Python，均只使用合成数据。

```sh
k=research-code/snn_mast_baseline/mechanism_a
r=research/records/2026-12-04-snn-propagation/mechanism-a
python3 -B "$k/ar7_closeout.py"
python3 -B "$k/ar7_summary.py"
python3 -B "$k/ar7_gate_plot.py" | diff -u "$r/AR7_GATES_20261223.svg" -
python3 -B "$k/ar7_plot.py" | diff -u "$r/AR7_EFFECTS_20261223.svg" -
PYTHONPATH="$k/.." python -B "$k/test_ar7.py" -v
PYTHONPATH="$k/.." python -B "$k/ar7_synthetic.py"
```

## 表格字典

`source=H` 表示 H→W，`source=W` 表示 W→H。H 是 HunyuanVideo，W 是 Wan2.1。`i1d1` 是 SNN，`i1d0` 是匹配连续臂，`excess` 是 SNN 差减连续差。`group` 中 `cal` 为校准真片，面板后的 `real/seen/held` 为开发真片、已见和未见假片。989 是主面板，993 在此基础上多 4 个祖先。除带 `_pp` 的列外，率与率差都以比例存储。乘 100 得百分数或百分点。

|表|内容及复查方法|
|---|---|
|[分步信号](ar7/steps.csv)|每端点每组每步。`activation` 为输入激活平均绝对值，`active_elements` 为非零元素数。`increased/decreased` 用绝对差严格大于 1e−6。分母每片每步 7×20×196。`mean/max/sd` 是门统计的跨片均值，`between_sd` 为各统计量片间总体标准差。|
|[干预与范围](ar7/guards.csv)|相同目标步配对。`changed_fraction` 为任一目标步输入激活改变的片占比，`element_fraction` 为改变元素比例。`low/high` 的分母为片步，`_pp` 为干预减 T0。`_s0/_s` 为各步片间总体标准差的均方根，`_ratio` 为加下限后的比值。`_min_step_ratio/_max_step_ratio`、最坏单步饱和差和下限命中为单步诊断。|
|[逐层变化](ar7/layers.csv)|只计目标步，`history` 从软复位后的读入状态开始，`v` 是复位前电位，`activation` 是激活。`mad` 先取逐元素绝对差再平均。`changed` 是任意非零差的片步次数，`appeared/vanished` 是相对上一层从无到有或从有到无。这里的精确非零与剂量判据的 1e−6 有别。|
|[分数和决策](ar7/scores.csv)|每端点每组。`delta` 为条件减 T0，`changed_stats` 起按片计数。`changed5/changed1` 是双阈值翻转。`ema+position+intercept` 重建该组平均 logit。|
|[两路逐步贡献](ar7/readout.csv)|各步门图统计经原始 EMA 以及直接位置项带来的有符号平均 logit，均不含偏置。总和加总截距复原平均分。逐片分解保存于云端 `readout/`。|
|[逐端点量](ar7/endpoints.csv)|每面板每端点每条件。`cut5/cut1` 都来自本模型 T0。`fpr/seen/held` 为判假率，`auroc` 分已见和未见，`auroc\|macro` 等权合并这两类 AUROC。|
|[绝对量和区间](ar7/levels.csv) · [配对差和区间](ar7/contrasts.csv)|`fixed` 用冻结阈值，`recalibrated` 用重抽 T0 校准真片的阈值。`equal5` 是开发真片等误报诊断。`point/lo/hi` 为三种子点值与配对区间，`s101` 等为逐种子，`omit103` 等为整种子删一。后者的 `_lo/_hi` 为固定剩余种子的条件区间。|
|[判决交换](ar7/exchanges.csv)|方向统一为右侧条件转向左侧，和主差同号。`gain/loss` 为多判假或少判假。真片上为新增误报与纠正误报，假片上为找回与新漏。`net=left−right=gain−loss`。该表的 `delta` 是左减右，和信号表不同。|
|[去重祖先](ar7/ancestors.csv)|`g_j/l_j` 为一个祖先发生 j 次对应交换的祖先数，`both_signs` 为两种转移都出现的祖先数。`source=both` 对两个方向的共同祖先去重，两个方向的未见假片对应不同视频。|
