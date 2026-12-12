# 夜间执行入口 · 2026-12-13

分支 `r016/propagation-e2`，确认包含 `1c7eb0c`。主机项目 `/root/autodl-tmp/cvpr27`，启动时单张 RTX 3080 Ti 空闲，可用数据盘 96 GiB。没有扩容。相对路径都以云端项目为根。 [实际训练和评测启动命令](overnight-launch-receipts/README.md)已按云端原件及哈希归档。

- 训练 `runs/r016_overnight_20261213_v1/`，提交 `b93bc9c9f586c5c77b8130c71cd42936be39ec18`。`launch.sh` 是实际命令入口，先预检再串行训练；`launcher.log`、`launcher.exit` 及 `curves/seed<种子>/<臂>/progress.json` 分别用于诊断、结束状态和进度。`complete.json` 只有在两次落盘评估的摘要一致后出现；比较点和最新可恢复点保留。短程 CPU/CUDA 随机状态及重启结果见[预检](OVERNIGHT_TRAIN_PREFLIGHT_20261213.json)。[种子 101 离散 918 步回执](OVERNIGHT_FIRST_CHECKPOINT_20261213.json)是首个训练检查点，单臂不能用于判定。采用[有限恢复脚本](../../../research-code/snn_mast_baseline/watch_p08_overnight.sh)，提交 `597329e`，云端 `watchdog-v2.log`。
- 独立分析 `runs/r016_overnight_assay_20261213_v1/`，选择和提取协议 `eef2edd`，[名单摘要](OVERNIGHT_COHORT_RECEIPT_20261213.json)。`start.sh` 指向 `17ad289` 运行快照，按 `features`、`lif`、`clean`、`micro` 分别记录退出码到 `stage-status.log`。只在 GPU 共享锁空闲时运行需要 GPU 的阶段；任何阶段的失败不阻断下一阶段。LIF 独立复验还需通过单独科学门槛。
- 来源 `runs/r016_hunyuan_lineage_20261213_v1/summary.json`，提交 `17ad289`，[已结项](OVERNIGHT_SOURCE_REVIEW_20261213.md)，无源视频输入和首出绑定。真实传播仍不放行。

[独立训练回执核验器](../../../research-code/snn_mast_baseline/verify_r016_overnight_training.py)只读重算权重与分数哈希、实际样本访问数、余弦学习率、校准阈值、成对初始化、采样顺序和终点封签。已在云端首份 918 步回执实跑；成对约束将在第二臂落盘后验收。

[独立队列身份复算](OVERNIGHT_COHORT_INDEPENDENT_AUDIT_20261213.json)使用[只读核验器](../../../research-code/snn_mast_baseline/verify_r016_overnight_cohorts.py)重算原始排除并集（320 个祖先）、两组各 200 个祖先的锁定顺序和样本摘要，并核对 399 个训练、400 个校准及 1,000 个开发祖先彼此无重叠。两组独立队列互斥；剂量与零剂量特征尚待产物落盘后另行核验。

[旧数据 CPU 只读复算](OVERNIGHT_ARCHIVE_REPLAY_20261213.json)已核验两批的归档 SHA、有序样本摘要与零剂量分数；旧 100 组在 5% 阈值的离散翻转数为 10/3/14，连续为 0/1/3。此次只锚定历史读数；新 GPU 回放仍须通过零剂量及原版翻转门槛。

[首臂 3,060 步封签](OVERNIGHT_FIRST_ARM_COMPLETE_20261213.json)：种子 101 离散臂于北京时间 00:30 完成，两个检查点均通过独立校验。实际 192,781 次样本访问，训练计算 1,460 秒，吞吐 132.04 样本/秒；采样器仍能返回下一批，但按协议显式停止。连续臂已自动接续，完成后再以实测双臂速度更新队列预估。

[种子 101 两臂 918 步回执](OVERNIGHT_FIRST_PAIR_918_20261213.json)已独立核验，权重初始化摘要、采样计划、实际样本访问数和学习率相同。连续臂继续沿同一轨迹跑至 3,060 步；918 步这份配对仅是中间检查点。

[首对 3,060 步验收](OVERNIGHT_FIRST_PAIR_COMPLETE_20261213.json)完成：种子 101 的四份评估回执、哈希、初始化、采样与校准通过复核。离散 / 连续臂实测吞吐 132.04/137.03 样本/秒。首对实际墙钟 48.8 分钟，按后续 13 对近似同速，预计北京时间 12 月 13 日 11:28 左右完成训练（不含独立 GPU 验收或故障恢复）。

[第二对验收](OVERNIGHT_SEED103_PAIR_COMPLETE_20261213.json)完成：种子 103 的四份检查点与终点封签通过独立核验，按协议先连续后离散。该对墙钟 48.6 分钟；以两对均速估算，单卡训练预计北京时间 12 月 13 日 11:27 左右结束，不含独立验收及恢复。已完成 2/14 对。

[第三对验收](OVERNIGHT_SEED107_PAIR_COMPLETE_20261213.json)完成：种子 107 先离散后连续，两臂在 918 和 3,060 步的权重、预测哈希、冻结校准及终点封签均通过独立核验；两臂的共同初始化和采样计划一致。墙钟 48.7 分钟。北京时间 02:31:44 完成；前三对近似同速下，训练预计 11:28 结束，不含后续 GPU 评测和故障恢复。已完成 3/14 对。

[LIF 只读核验器](../../../research-code/snn_mast_baseline/verify_r016_overnight_lif.py)用冻结权重哈希、历史阈值和云端逐条回执复核自然轨迹、空掩码和末帧复位控制，重算近减远的净错误、祖先配对区间和解封条件。用历史分数构造的测试回执已通过，并能拒绝被反转的解封决定；该检查只验证核验器，实际 LIF 实验尚未出结果。

[表格导出器](../../../research-code/snn_mast_baseline/export_r016_overnight_tables.py)从聚合回执生成训练与微扰表，并逐种子保留 LIF 未干预、近阈值替换和等量远处对照的全部请求分母、翻转方向、净错误、实测 FPR、两类召回及内部漂移。先查训练任务退出、两个检查点及完成矩阵，再核验各独立验收回执；若运行出错，分别记录工程原因和仍可使用的结果。仅上传回执、紧凑汇总和绘图；权重、样本级预测与特征留云端。初始短检和首个检查点不当作科学验收，最终判读等十四对完成。
