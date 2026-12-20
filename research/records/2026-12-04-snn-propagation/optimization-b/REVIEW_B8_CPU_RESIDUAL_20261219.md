# B8 CPU residual 敏感性诊断 · 2026-12-19

**结果：当前 CPU residual 差异不随线程数、批大小或 tensor memory format 改变；B7 输入门继续失败。** 云端 `b8_screen_replay_v1/attempt-07-cpu-diagnostic` 以退出码 `0` 完成，CPU-only。

- 固定原 15 行输入（N3 6、B4 9），运行 24 种配置：threads 1/2/4 × batch 1/4/6/15 × contiguous/channels-last-3D。每个样本的 residual 最大差在全部配置下完全一致。
- N3 各设置最大误差均为 `2.86102294921875e-6`；B4 均为 `7.62939453125e-6`。每个池的 24/24 设置仍超过原 `1e-6` 阈值。
- 这排除当前所测 CPU 线程、批组成和 5D 内存格式对误差的解释；与同 RGB CPU/CUDA 对照中 CUDA 逐位匹配缓存的观察一致，差异更可能来自设备算子实现或未还原的历史生产环境。历史 PyTorch/CUDA/cuDNN 封签仍未找到。
- B7 的 CPU 判据未改，固定输入门仍失败；N3 `scaled` 不放行。无 GPU 请求、检测分数、训练或权重更新。B8 根结束时 `513,082,291` bytes、云盘余量 `73,624,305,664` bytes，未触发停止线。

只读机器回执：[B8_CPU_RESIDUAL_RECEIPT_20261219.json](B8_CPU_RESIDUAL_RECEIPT_20261219.json)。原始 24 配置逐样本表留云端 `runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/attempt-07-cpu-diagnostic/results/cpu-residual-diagnostic.json`。

**行动结论：** 不再调整 CPU 批次、线程或布局来追求阈值通过；下一项若有合法的缓存构建环境封签，应核对生产设备/库版本，否则把历史运行环境缺失保留为未解项。已完成的证据不足以改变 B7 门槛。
