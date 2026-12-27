# P1 复核入口

协议提交 `951818f`；执行 `35e80f2274734012ce39d3d9848900af0062e2da`。训练、逐视频分数、原生材料只留云端。前批原片与转码缓存归属 `runs/snn_event_20261225_v1/data/`；旧锚点来自 `runs/snn_event_match_20261226_v1/balance1/`。

本地只核汇总：在项目根运行 `python3 -B research-code/snn_mast_baseline/event_control/p1_report.py`。校验计划、配置和四份结果摘要；逐来源核对基准在 1% 和 5% 的判决数、与旧差分通信计数对应及预算守恒，生成 `rates.csv`。`python3 -B research-code/snn_mast_baseline/event_control/p1_check.py` 需 NumPy、PyTorch；用有理数标量规则和浮点参考检查分块、错位、边界和因果性。两者均不是新的独立科学验证。

在 `35e80f2` 所在树中，以 `python3 -B research-code/snn_mast_baseline/event_control/p1_archive.py 35e80f2` 输出精确 Git tar，SHA256 见回执。云端项目下工作目录 `runs/snn_event_next_20261226_v1/p1/`；`code/<执行全 SHA>/code.tar` 原样解包到同级 `src/`，入口为 `src/research-code/snn_mast_baseline/event_control/p1_run.py`，解释器为项目下 `environment/venv/bin/python -B -u`。运行时核对 tar 全部字节和上游目录摘要。程序不允许覆盖已完成回执。重现须在保留旧批目录的独立环境，输出目录事前为空。

`scores.npz` 按 `ids`（含训练、校准、原片开发）及 `cids`（仅同片 CRF32 开发）索引，键 `{DI,DR,DS,FI,FR,FS,ZI,ZR,ZS}_{clean,crf32}`。每个 ID 只有一位祖先代表，九源指标排除已见和混合来源；语义从父批冻结参照恢复。`models.json` 存 9 个独立重拟合的标准化参数和带截距分类权重。`usage.json` 为整开发视图的开销，含已见与混合来源，不能与 6,876+2,000 的主分母混用；F 仅为连续强度，不作脉冲开销主张。`estimates{5,1}.json` 同时报冻结阈值和重抽校准的逐源等权 95% 区间，比例单位；`lift_DF` 指 `(DR−DI)−(FR−FI)`，`crf32_minus_clean` 再扣掉原片的相应效应。

事后机制诊断在锁定 P1 结果后执行。补充协议 `e0abcf4`，诊断 `2348deec381d737d52eee0d7883d5636d691aeb1`，相同归档方式，入口换为 `p1_common.py`。只读旧缓存和 P1 回执，写 `common.json`，不改动训练输出。`p1_report.py` 也核验事后诊断的转移单位数、各分母、共模与无转移池的分歧不变。
