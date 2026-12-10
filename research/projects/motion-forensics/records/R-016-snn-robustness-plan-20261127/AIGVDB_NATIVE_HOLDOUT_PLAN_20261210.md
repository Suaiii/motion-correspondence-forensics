# R-016 AIGVDBench 原生时序留出队列计划

2026-12-10，北京时间。固定 AIGVDBench revision `bf48acaa4920990af3dd2a511ea88e63354df305` 的官方 train、val、test split 文件和 Real、HunyuanVideo、Wan2.1 三个 ZIP 中央目录。test split 有 3,000 行、2,953 个源前缀，474 个源前缀也出现在官方 train/val，全部排除。再排除 10,304 个 R-016 既有来源 ID，包括 N3、N2、H1/H3 已用来源和 325 条独立真实 calibration 来源。

官方 test 清单中有 1,987 个剩余 source ID，各自至少有一个相同 `Video_id` 同时存在于 Real、HunyuanVideo、Wan2.1 三个官方 ZIP。来源身份按官方文件名前缀映射；样本成员在三个 ZIP 中逐名完全对应。用固定 salt `r016-native-holdout-v1` 对源 ID 哈希排序，预分配 400 个 train、400 个真实 calibration、1,000 个 development-test 来源祖先，余下 187 个保留。test 集每个祖先对应真实、HunyuanVideo、Wan2.1 各一条视频。校准集只取真实片，训练集每来源保留三臂素材。

公开轻量清单已生成，4,600 行，SHA-256 为 `bdc3154fb74a05d82ff821c107f61c4d425fbfdf6a58171e78a3f1092d833efd`。官方成员元数据估算压缩与解压后均约 15.1 GB。源视频留在云端，云端目标为 `runs/r016_temporal_20261210/aigvdb_native_holdout_v1/`。原始媒体进入密集/稀疏统一重编码前，要复验 ZIP CRC、成员大小、文件 SHA、原生 PTS 和同一秒 8 个独立帧资格。源视频经过共同几何与 H.264 重新编码后，再成对构造 8 独立源帧与 4 帧重复填 8 步版本。任何来源中一条处理条件不合格时，整祖先从配对队列剔除。

## 与既有校准证据的区分

新 calibration 来源与 development-test 祖先分离。模型权重在清单冻结前训练完成。清单的 evaluation split 尚未送入模型。OpenVidHD 与本轮 AIGVDBench 两批均只对 N3 开发评分用于阈值迁移诊断，不能替代这个尚未评分的新开发集。

## 复现代码

索引固定 release ZIP 中官方 test 成员用 `index_aigvdb_native_archives.py`，读取 ZIP central directory 时只发 HTTP Range，不下载视频包。`plan_aigvdb_native_holdout.py` 用固定 official split、先前 R-016 source ID ledger 和三个 ZIP catalog 生成这一清单。`stream_aigvdb_native_holdout.py` 对所选成员逐条解压 CRC/size 核验，并将内容流式送到云端。`verify_aigvdb_native_holdout.py` 在云端复验完整文件，输出 SHA 回执与未完成项清单。传输三条文件 smoke test 已通过，官方 ZIP CRC、成员大小及云端落盘大小吻合。

在本次规划提交时，4,600 条文件的 HTTP Range→SSH 云端流式传输仍运行中，已有云端原始媒体但尚无整批完成回执。科学评分、原生 PTS 资格与共同编码评估均待传输完成。

执行清单位于云端 `runs/r016_temporal_20261210/aigvdb_native_holdout_v1/plan/manifest.jsonl`。完整传输命令在本地认证环境中运行 `python3 research-code/snn_mast_baseline/stream_aigvdb_native_holdout.py <manifest.jsonl> /root/autodl-tmp/cvpr27/runs/r016_temporal_20261210/aigvdb_native_holdout_v1 --ssh-target root@connect.westb.seetacloud.com --ssh-port 48643 --workers 4`。随后在云端运行 `python verify_aigvdb_native_holdout.py plan/manifest.jsonl <cohort_root> plan/transfer_receipt.json plan/transfer_remaining.jsonl`；退出码 0 才表示所有成员存在且文件长度与官方 CRC32 相符。逐条 SHA-256 在同一验证阶段计算。
