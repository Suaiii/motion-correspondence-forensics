# B8 实现复核 · 2026-12-17

## 当前状态

预注册代码本地检查通过，云端 attempt-01/02 已执行但均在候选输出前遇到实现错误；B8 仍不放行 N3 初始化。本记录只证明实现门槛，不证明数据门槛。

## 已闭合的实现项

- 试点候选器将 96 条冻结当前干扰项和构造控制目标放入同一个不透明目标库；top-50 按固定缓存行号破同分，不使用余弦 `0.8` 截断。
- 构造控制用独立的公共 `gpu-exec` X-CLIP worker 生成向量。候选器只读盲态输入；独立路由复算后才写入私有真值映射。
- 直接 lineage、媒体 SHA、首窗哈希、首窗余弦和 embedding top-50 分通道计数，并保存每个通道分母、并集和候选输出哈希。
- 当前行首窗签名失败不会从向量 top-50 分母移除；扩展多时刻只在两侧签名均有效且实际 PTS 唯一时计入，失败原因和覆盖分母保留。
- 多时刻 PTS 使用精确有理数做唯一、严格递增匹配；top-50、首窗哈希、首窗余弦和直接身份路由分别由独立实现复算。
- 首窗预处理改为 PyAV `VideoFrame.reformat(160,96,rgb24)`，与 B1 生产路径一致；扩展窗只比较全帧/中心 DCT pHash。
- 输入回放锁定 N3/B4 生产代码、缓存/清单、X-CLIP 权重、B4 三角色 dense/sparse 交错批次和逐路五通道报告。

## 验证证据

- `b8_screen_core.py` 内建自测 13 项通过。
- `test_b8_screen_core.py`、`test_b8_screen_verify.py`、`test_b8_screen_candidates.py` 共 13 项通过。
- 六个 B8 Python 脚本通过 `py_compile`；配置通过 JSON 解析；`git diff --check` 通过。
- 云端只读重数核对 N3 训练 19,560 个不同祖先（Kinetics/Pika 各 9,780），当前库训练/校准/开发为 1,197/400/3,000 行，角色分母为训练各 399、开发各 1,000、校准真片 400。
- 云端只读哈希核对 N3 manifest/cache、N3 producer、当前 dense cache、qualification、X-CLIP、公共 GPU helper，以及 B7 实际回放源码/结果/config，均匹配 B8 冻结值。
- 本机没有 PyAV，故媒体解码、X-CLIP 和公共 GPU 锁尚未验证。
- attempt-01/02 运行现场和退出位置分别见 [attempt-01 复盘](REVIEW_B8_ATTEMPT01_20261217.md) 与 [attempt-02 复盘](REVIEW_B8_ATTEMPT02_20261217.md)。两次运行均未写出候选/控制结果；attempt-02 已完成 CUDA 特征前向但在跨设备逐位比较时退出。attempt-03 使用独立目录。

## 尚未证明

- 云端真实 24 条 query、96 条干扰项和构造目标的候选分母、首窗命中、多时刻命中、负对误标。
- 固定 15 行 CUDA 特征回放及 CPU/CUDA 差异解释。
- B7 两项资格门是否通过；在这些数据证据完成前保持初始化不放行。
