# START A 复查入口

分支 `snn/retention-a`，共同基点 `74fae9fe4c6b6163050bc7f6287d045de54c3419`。执行提交 `15c94da42c71d0ba61be05e4b2fe05240490a41b`，`git archive` 包 SHA-256 为 `4a50940d934cdfb33a293683a1ff47b7ace190a67303ff0ad82ab01251a1f3ad`。参见[冻结方案](PREREG.md)、[配置](config.json)和[回执](results/receipt.json)。首轮核验脚本导入错误已在独立的 [CPU 恢复提交](RECOVERY.md) `08cc89ec18e0084b0cca7b47ff40ef6fc1c64a40` 修复。恢复包 SHA-256 为 `9cdb9115222d48769f29b994aa55a32bf0de1ac1329a88c4497f791374857fdd`，配置、原推理和统计代码逐字节不变。下述命令不会训练或追加实验。

## 本地核数

从仓库根执行。前两条只用 Python 标准库。第一条从全体真、未见假整数重建各向净差、等权宏、逐种子和去一，核对区间表中的点估计与门槛。第二条加验通道匹配、实际剂量、零响应、饱和、锁与资源回执。加 `--plot` 可再生图。逐片数据只在服务器，本地区间取自经哈希核验的表。

```sh
python3 -B research-code/snn_mast_baseline/retention_a/recount.py
python3 -B research-code/snn_mast_baseline/retention_a/summarize.py
```

在装有 NumPy、PyTorch 的本地 Python 3.11+ 环境运行合成检查。执行前 9 项，复算恢复时追加两臂整批与尾批对照、FP32 阈值往返，共 11 项。合成输入不接触归档分数。推理、统计和复查代码见[本批实现](../../../../research-code/snn_mast_baseline/retention_a/)。

```sh
cd research-code/snn_mast_baseline/retention_a
python -B -m unittest discover -v
```

## 云端从逐片分数重算

已有服务器从项目根运行，隐藏 CUDA。此命令只读。校验 Git 档案、配置、输入索引、分片和工作点，直接重算 84 对训练通道、剂量表、全部交换以及两个面板全部统计区间。主实现按权重累积分布，复查显式展开被抽中的祖先、校准片与种子下标，对完整三元组求和。末行返回最大误差和门槛。两种算法为同一执行方实现，不能代替总控独立科学复核。

```sh
cd /root/autodl-tmp/cvpr27
base=runs/snn_ab_20261213_v1/mech_a/retention_a_v1
r=$base/15c94da42c71d0ba61be05e4b2fe05240490a41b
v=$base/08cc89ec18e0084b0cca7b47ff40ef6fc1c64a40
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 /root/miniconda3/bin/python -B "$v/code/research-code/snn_mast_baseline/retention_a/closeout.py"
```

`$r/code.tar` 保存 Git 快照。`inputs.json` 是 CPU 准入，`admitted101.json`、`admitted12.json` 绑定模型回执。`models/<种子>-<训练方向>-<臂>/` 内 `selection.json` 为训练片选择，`admission.json` 为复现，`paired.npz` 保存训练活动、全局行、冻结分数和逐片剂量，`complete.json` 绑定哈希和状态。`logs/` 记录每次等待与退出。原表在 `$r/export/`，首轮核验失败见 `$r/exit.json`。`$v/export/` 保留逐字节相同的六张表、恢复后的总回执和绑定回执的 `exit.json`。`$v/audit.log` 是独立复算日志。已再次实跑无写入命令，两个面板的 37,800 项核数最大差为 1.80×10⁻¹⁴，回执哈希未变。没有解封或使用独立材料。

## 读表

- [endpoints](results/endpoints.csv)，每种子、方向、臂、条件、工作点列每角色分母和计数。`train=H` 表示 H→W，`train=W` 表示 W→H。`fixed5`、`fixed1` 固定原片阈值。`equal5` 在边界同分组按比例插值，只有诊断率，没有整数判决。
- [exchanges](results/exchanges.csv) 从 `before` 到 `after`。`net=held_found−held_lost−fp_added+fp_corrected`，`gain_pp=100×net/(real_n+held_n)`。已见列只诊断。不同种子和方向重复使用来源，不把累计判决视为独立来源。
- [intervals](results/intervals.csv) 的 `CtoP` 表示从 C 到 P。`gain_pp` 是前者 E 减后者 E，其他 `delta_pp` 是后者率减前者率。`point,lo,hi` 为三种子等权估计与来源、整种子配对 95% 区间。`seed*`、`omit*` 保留指定种子或去掉指定种子，附条件区间。`recal5/1` 表示另重抽原始校准真片的敏感性分析。`macro` 为两方向等权。`i1d1-i1d0` 表示离散改善扣掉连续改善。
- [matches](results/matches.csv) 的 `group` 与 `p,c` 都从 0 编号，后者在各路 20 个子通道内编号。`p_d,c_d` 保留假减真的符号，选择按绝对值。按[特征定义](../../../../research-code/snn_mast_baseline/features.py)，路 0 至 6 依次为拉普拉斯变化、梯度幅值变化、色度变化、RGB 绝对帧差、帧差的变化、X-CLIP 局部位移及曲率。
- [dose](results/dose.csv) 逐路计数。`l1` 为绝对改变量总和，`mean_abs` 除以含零差的全部请求位置，`mean_abs_changed` 仅在变化位置计算。`up/down` 以原片供体减处理片为准。`u_zero/u_sat` 是替换前等于 0/1 的数目，`donor_zero/donor_sat` 是替换后数目。`changed_clips` 是本路至少一个位置有变化的片数。
- [balance](results/balance.csv) 在 989 面板按训练方向、臂和角色合计。这里 P、C 的 `l1`、`changed`、`zero` 和 `sat` 均已除全部请求位置。`clip_channel_coverage` 分母为片×种子×路。`activity_flags` 以每方向的 3×7 对计，按角色重复列出，不再相加。失配用于限制解释，不改变分母。
