# A-R5 工程验收与只读复算

[结项判断](AR5_REVIEW_20261222.md) · [机器回执](AR5_RECEIPT_20261222.json) · [预注册](AR5_PREREG_20261221.md) · [实际冻结配置](AR5_CONFIG_20261221.json) · [共同合同](../joint-ab/ar5-b9/ROUND.json)

## 版本与交接

分支为 `snn/mechanism-a`。各阶段文件位于仓库的 `research-code/snn_mast_baseline/mechanism_a/` 或 `research/records/2026-12-04-snn-propagation/mechanism-a/`。下表时间为北京时间。机器回执的 `resources.utc` 使用 UTC。

| 环节 | 版本或时间 | 核对结果 |
|---|---|---|
| 总控发布 | `319a9cd04e3a79a6f79eb8e691519cf80aa1794c` | 本线 12 月 21 日 22:35:09 快进，恢复时已是该提交的后代 |
| 预注册和 v1 | `1152c51d998afa0bd585cadf6ffb78aa223412c8` | 22:48:27 推送。准备训练输入时发现缓存无 `original_sha256`，退出 1，未拿 GPU，保留 [v1 回执](AR5_V1_INPUT_RECEIPT_20261221.json) |
| v2 训练和主分析 | `819368f635f40631651e28441e9afe6faa809752` | 23:07:06 推送。23:08:22 云端归档，21 个文件逐一与 Git 一致 |
| 训练覆盖 | `2e9bebce3347610b6565070912917d712cf96938` | [训练资格回执](AR5_COVERAGE_20261221.json)，不改变运行快照 |
| 先导、全量输入、首组 | 23:25:28、23:46:17、12 月 22 日 00:24:07 | 四个训练行先导、校准和开发材料、四个 101 端点依次验收 |
| 队列退出 | 12 月 22 日 01:44:44 | `stopped_common_screen`，退出码 0，对齐 12，错配训练 0 |
| 只读复算和表格 | `69a90165264c01e5e1f02e53338a5c46a030bb18` | 单独上传至 v2 的 `closeout-69a90165264c/`，复算退出码 0 |

v2 将跨划分媒体核查绑定到缓存和资格台账均有的 `expected_sha256`，从资格台账读取 `window_start_pts` 和流时基。未丢弃原生帧和 RGB 核对。另修正复算脚本遍历时对非对比项的处理。匹配器、采样、训练、判读与停止阈值保持预注册值。v1 目录和失败日志保留。恢复检查时本地与远端均为 `2e9bebc`，云端已有 11 个完整端点，第 12 个由原队列继续完成，没有重复提交任务。

云端项目根为 `/root/autodl-tmp/cvpr27`，运行目录为 `runs/snn_ab_20261213_v1/mech_a/ar5_transport_v2/`。下列 SHA-256 可在原处核对。

| 文件 | SHA-256 |
|---|---|
| `snapshot.tar` | `4244752895540fc2eb79416dc6893b84f2d925097337d480b14d2c813d30396c` |
| `snapshot/` 内的 `AR5_CONFIG_20261221.json` | `f3d600d86c6686094761a305756a2dd9886ae76684cd1a303725209f7bcacea4` |
| `aligned-analysis.json` | `164ae1afbb90b8897ea1e8f5e3495af82577572d09cc526615eac53636116e4b` |
| `aligned-audit.json` | `c96835a3b05dfed5f2fb9b76ae8d643e55dfceca35b4b08d8e04c8ef89a24964` |
| `closeout-69a90165264c/source.tar` | `3302b44ee23859bb24170e3617e77f97b7cb46e9832daf0ce37ce48ae8268145` |
| `closeout-69a90165264c/receipt.json` 和仓库内的 `AR5_RECEIPT_20261222.json` | `42a970e44a403f448ded6118128bc636a5cc676d691c1a9ed245db8441cb4dae` |

## 只读复算命令

以下命令已在云端项目根执行。只用 CPU，标准输出为紧凑回执及表格校验值。无需解码视频、重新推理、训练或重启队列。复算不调用原评估函数，不改原始分析或回执。

```sh
cd /root/autodl-tmp/cvpr27
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/root/miniconda3/bin/python
r=runs/snn_ab_20261213_v1/mech_a/ar5_transport_v2
p="$r/closeout-69a90165264c/research-code/snn_mast_baseline/mechanism_a"
"$py" -B "$p/ar5_evidence.py" "$r"
for section in endpoints contrasts motion
do
    "$py" -B "$p/ar5_tables.py" "$r/aligned-analysis.json" "$section" | sha256sum
done
```

核对 `cpu_recheck.status=pass`、`cpu_recheck.aligned_pass=false`。三项哈希应与 `exports` 对应。两次复算结果除 `cpu_recheck.seconds` 外逐字段相同。旧 B4 D 身份可另用私有快照中的 `check_cloud.py` 复算。

```sh
"$py" -B "$r/snapshot/research/records/2026-12-04-snn-propagation/joint-ab/ar5-b9/check_cloud.py"
```

在本地本线仓库根，`python3` 指向安装了 PyTorch 和 NumPy 的项目环境即可执行下列检查。图表校验仅依赖标准库。

```sh
k=research-code/snn_mast_baseline/mechanism_a
batch=research/records/2026-12-04-snn-propagation
round="$batch/joint-ab/ar5-b9"
python3 -B "$round/baseline.py" | diff -u "$round/B4_D_REFERENCE.json" -
python3 -B "$round/check_b4_structure.py"
PYTHONPATH="$k/.." python3 -B "$k/test_ar5_transport.py" -v
python3 -B "$k/test_ar5_recheck.py" -v
python3 -B "$k/ar5_plot.py" | diff -u "$batch/mechanism-a/AR5_EFFECTS_20261222.svg" -
```

从本线 Git 对象重新打包也得到与 `snapshot.tar` 一致的 SHA-256。沿用上面的 `k`、`batch` 和 `round` 变量可在本地只读核对。

```sh
git archive 819368f635f40631651e28441e9afe6faa809752 \
    "$k/ar5_inputs.py" "$k/ar5_audit.py" "$k/ar5_train.py" "$k/ar5_queue.py" \
    "$k/ar5_transport.py" "$k/ar5_stats.py" "$k/test_ar5_transport.py" \
    "$batch/joint-ab/ROUND_TRANSFER_20261215.json" "$round" \
    "$batch/mechanism-a/AR5_CONFIG_20261221.json" "$batch/mechanism-a/AR5_PREREG_20261221.md" \
    | shasum -a 256
```

## 输入和位置表

- [输入核对](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_inputs.py)从 B4 `views.json` 的全局行号连接七通道缓存、资格台账和原片。验证原片字节、原生 PTS、帧序、解码哈希、窗口起点和时基，沿用 B4 的中心方裁、首窗 8 Hz 插值及 `normalize_pixels` 统一编码的 224 视图。逐行对齐 `original_rgb_sha256`，不加 M 的 320 缩放。4,597 行缓存中只使用登记的 4,576 行，包括训练 1,197、校准真片 400、开发 2,979。989 与 993 的索引文件及小端行号摘要通过验证。四项跨划分交叉计数均为零，见回执 `cross_split_overlap`。
- [位置表和积分](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_transport.py)使用 [0,1] RGB 的灰度 `0.299R + 0.587G + 0.114B`。每格 16×16 像素，搜索两格内的界内整数位移。正反向均要求双块标准差至少 4/255、最佳 MAE 至多 24/255、次优差至少 1/255、最佳与次优之比至多 0.8，并且往返准确。并列、越界和低可靠度回退同格。零基时刻 2 至 7 用同一索引读取所有通道的复位后历史，梯度穿过 `gather`。
- 错配在同一片同一时刻的原非零位置用固定盐与样本 ID 抽取等平方距离、不同方向的合法格。无可选格才保留原位置。复算独立枚举合法集合并重放抽样，核对每个位置的掩码、位移和错配。校准和开发共用已经冻结的训练算法。原片、稠密输入和新位置表均留云端。

每个训练角色分母为 399×6×196＝469,224。帧差取七次原始相邻帧差的均值。匹配残差先在片内可靠位置取平均，再对有可靠匹配的片取平均，包含可靠同格。位移均值以全部位置为分母。往返失配只计正向通过置信条件但反向未返回的候选。

| 训练角色 | 灰度帧差 | RGB 帧差 | 匹配残差 | 平均位移（格） | 可靠非零 | 往返失配 | 错配成功率 | 不可改动数和比例 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 真片 | 0.04074 | 0.04232 | 0.02708 | 0.01397 | 5,149 | 9,120 | 99.748% | 13（0.252%） |
| H | 0.03050 | 0.03240 | 0.02066 | 0.01371 | 4,820 | 7,646 | 99.896% | 5（0.104%） |
| W | 0.03719 | 0.03932 | 0.02215 | 0.02006 | 7,085 | 9,765 | 99.873% | 9（0.127%） |

各训练角色均超过 1% 工程线。静止疑似误配按非零移动同时原格 MAE ≤1/255 统计，三类均为零。最优与次优之差已要求至少 1/255，这个代理几乎被匹配条件排除，无法用它估计真实误配率。合成静止、平移、越界和遮挡有已知真值。实际校准和开发分角色数值见回执 `fields.split_role`。

## 工程先导和完整训练

合成检查中的移动弱刺激在同格、理想对齐、反向错配下分别有 0、6、0 个非零输出，静止刺激为 6、0、0。另有三项[机制单测](../../../../research-code/snn_mast_baseline/mechanism_a/test_ar5_transport.py)和四项[复算单测](../../../../research-code/snn_mast_baseline/mechanism_a/test_ar5_recheck.py)通过，覆盖恒等梯度、前两步不动、权重和优化器重启、同分阈值、重抽权重、判据边界和损坏输入。

101 的每个先导用对应冻结 D 模型在本方向 798 条训练片上回放。显式恒等索引与原路最大分数差均为零。输入活动量为激活输出的均值，连续臂没有离散放电。翻转按 D 的冻结阈值计算，分数变化和判决翻转均相对同格。

| 方向与臂 | 输入活动量，同格 / 对齐 / 错配 | 分数改变，对齐 / 错配 | 5% 翻转，对齐 / 错配 | 1% 翻转，对齐 / 错配 |
|---|---|---:|---:|---:|
| H→W SNN | 0.142557 / 0.142536 / 0.142528 | 564 / 566 | 3 / 3 | 0 / 4 |
| H→W 连续 | 0.144276 / 0.144254 / 0.144245 | 552 / 559 | 2 / 1 | 1 / 1 |
| W→H SNN | 0.144292 / 0.144264 / 0.144250 | 601 / 601 | 8 / 7 | 7 / 7 |
| W→H 连续 | 0.144598 / 0.144572 / 0.144560 | 598 / 599 | 4 / 1 | 1 / 4 |

[训练器](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_train.py)逐端点比对 B4 D 的 `initial_sha256`、`order` 和 `lr`。每端点 580 批 64、32 批 45，共 612 次更新、38,560 片次，两类各 19,280，微批 8。沿用 BN、AdamW、余弦调度和梯度裁剪。FP32 下离散用 Triton 融合 ATan 反向，连续用 Torch。12 个 D 末态分别回放 400 条校准和 2,979 条开发分数，最大差 0，两个阈值的校准与开发判决翻转均为 0。没有重训 D。

[可恢复队列](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_queue.py)按整模型调用公共 `gpu-exec` 共 16 次，4 个先导、12 个训练端点。输入每 24 行封存分片。训练在更新 4、100、200、300、400、500、600、612 记录进度，原子更新 `latest.pt`。第 4 步保存并恢复模型、优化器、调度、CPU/CUDA RNG 及下一批身份，末态重载评分逐位相等。12 个正式端点均无中断续跑。只读复核重新打开每个末态，核对步数、访问、网络层、原头、回放记录及检查点和分数哈希。

| v2 资源和计时 | 实测 |
|---|---:|
| 训练与评估材料的 CPU 阶段墙钟 | 427.30 秒、1,248.70 秒 |
| 总更新与样本访问 | 7,344 次、462,720 片次 |
| 训练含取批，另列检查点 I/O | 3,520.08 秒、33.30 秒 |
| 吞吐，总体 / SNN / 连续 | 131.45 / 128.71 / 134.31 片次每秒 |
| 新端点评分、重载与重评 | 246.40 秒 |
| 队列统计和原复算进程墙钟 | 37.68 秒、5.74 秒 |
| 16 次 GPU 命令扣等待后的总墙钟 | 4,056.97 秒，约 1.127 小时 |
| 另列公共锁等待 | 3,600.06 秒 |
| 各命令累计墙钟，含排队和 CPU | 9,376.44 秒 |
| 峰值已分配显存、模型目录大小、阶段记录最小余盘 | 2.014 GiB、0.653 GiB、66.99 GiB |

GPU 命令扣等待的时间包含进程启动、文件装载和 D 回放。新端点评分计时包含两次评分及重载，D 回放没有单独计时。CPU 准备、统计、复算均未持卡。未扩容。逐端点吞吐、时长、峰值、排队、退出码与哈希见回执 `trained`，先导见 `pilots`。

## 统计核验范围

[主实现](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_stats.py)与[队列内复算](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_audit.py)对齐 1,026 个数值和 3,840 个整数，最大差 `5.55e-17`。额外的[只读入口](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_evidence.py)从归档全局行号重建角色和祖先，使用[独立统计实现](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_recheck.py)从逐片分数重算冻结、重校准、等误报和 AUROC。按升序加权分位重取阈值，按真片经验分布给同分半分，复算全部 4,000 次配对区间及离散增益差。5,476 个数值最大绝对差 `2.08e-17`，3,840 个整数完全相同。两套实现的核查范围有重叠，数量不累加。这是 A 线代码复算，正式独立科学复核留给总控。

[表格脚本](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_tables.py)输出的率和差值使用比例。`train` 指训练生成器，`held` 为未见召回，`equal5` 固定指开发 5% 误报插值。`gains` 和 `losses` 分别表示由未报假变为报假和由报假变为未报假，真片对应新增和纠正误报。`discrete_excess` 是离散增益减连续增益。运动表后缀 `_5` 和 `_1` 表示各自冻结工作点。`D` 行无更早比较对象，交换计数留空。[绘图脚本](../../../../research-code/snn_mast_baseline/mechanism_a/ar5_plot.py)校验三表哈希并逐模型合计两种分层，核对与端点的整数差。
