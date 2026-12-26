# 复核单条视频

[加权历史脉冲版](trace_v1.json) · [全量回放](trace.json) · [原视频重解码](trace_native.json) · [推理程序](../../../../research-code/snn_mast_baseline/event_control/match_detector.py)。开发候选，时序专家独立出分；完整版另用冻结 X-CLIP 的全局视频向量。仓库根目录执行：

```bash
python -B research-code/snn_mast_baseline/event_control/match_detector.py \
  --video sample.mp4 --checkpoint /root/autodl-tmp/cvpr27/cache/xclip-base-patch16-d6184e3 --device cpu
python -B research-code/snn_mast_baseline/event_control/match_detector.py --npy grids.npy
```

- 原视频支持 `--video clip1.mp4 clip2.mp4` 复用同一主干，依赖项目环境中的 PyAV、PyTorch、Transformers 和 NumPy。GPU 用 `--device cuda:0`，共享实例按训练队列锁调度。X-CLIP 和 features.py 有摘要保护，原生 8 个时刻须互不重复且覆盖起始 7/8 秒；只判首窗，不代表其余时段。沿用项目 [0,1] RGB 输入，禁止在原权重上擅换归一化。
- 缓存方式只需 NumPy。输入原始残差 `.npy`，形状 `8×7×14×14`，或前加批量维度。前三路为结构残差，后四路为帧差、二阶帧差和两路局部轨迹；第 0 步全零，第 1 步的两路二阶量全零。不要输入 RGB、已量化的发放或隐层特征。该入口仅返回 temporal。
- 完整入口每条视频打印一行 JSON：`temporal`、`semantic` 为各自的逻辑分数，`fusion` 为两路分别按 1,000 条校准真片标准化后的均值。每项带 `score`、`threshold` 和 `flagged`；严格大于阈值才标记为疑似生成。三者不是概率，不能直接拿两路原始分数相加。默认 5% 目标，`--target 1` 使用同一校准真片第 11 大，实际误报见[逐条件结果](../balance1/fused.json)。
- [简版计数模型](d_count_v1.json) 单独通过 [match_predict.py](../../../../research-code/snn_mast_baseline/event_control/match_predict.py) 调用，支持 `--npy` 或单文件 `--video`。这是 bank4 的 896 维原始版本，不含历史预测、训练代价调整或融合。两套头不能互换。原始复核：[缓存](receipt.json)、[原视频](native.json)。

完整版从 23,557 条原片缓存和 10,544 条同片转码缓存回放三路、各两个工作点，共 204,606 个判决与训练管线一致。另在共同子集按来源各取 ID 最靠前的一条，12 条原片与 12 条转码片从原生 PTS 解码，144 个判决零差异，最大分数绝对差小于 6×10⁻¹⁴。这是程序一致性验证，样本在开发阶段已暴露；没有额外的 34,101 条独立测试视频。

**校准边界。** 使用各包内随权重提供的原片阈值。简版 [导出回执](receipt.json) 中，若将训练实现的浮点阈值原封不动用于 NumPy，在原片 5% 和 1% 各出现 1 个边界差异，转码均为 0；[导出检查](../../../../research-code/snn_mast_baseline/event_control/match_export.py) 限定为原校准边界样本。两版均使用同一批校准真片在各自实现里取同样的第 51 / 11 大，核对定义边界的视频一致；随包阈值下全量判决零差异。禁止使用处理片或开发真假标签另调阈值。

## 只传带符号的脉冲，再独立出分

[收发入口](../../../../research-code/snn_mast_baseline/event_control/match_stream.py) · [全量互验](stream.json) · [发放开销](../predict1/usage.json) · [发放协议](../PREDICT.md)。从仓库根执行，`pulses.npy` 必须为新文件：

```bash
python -B research-code/snn_mast_baseline/event_control/match_stream.py \
  --video sample.mp4 --checkpoint /root/autodl-tmp/cvpr27/cache/xclip-base-patch16-d6184e3 \
  --device cpu --emit pulses.npy
python -B research-code/snn_mast_baseline/event_control/match_stream.py --messages pulses.npy
```

第一步可改为 `--npy grids.npy --emit pulses.npy`，只需 NumPy。第二步不读视频、语义、来源和像素残差；原片与转码片都使用包内相同的阈值。`--target 1` 切到原片 1% 工作点。两次输出的 `temporal` 应相同。第二步没有 `semantic` 和 `fusion`；只有原视频入口提供这两路。录制时仅限一个窗口。批量回放支持 `[B,8,7,14,14]`。

脉冲为 `int8`，取值 −16..16。每段每通道从 8 初始化。第 0 步不发，第 1 步第 5、7 路不发；其余时刻发当前计数减上一次接收值，接收端累加并掩掉未定义位置。由于首值与时间掩码固定，接收端不需要携带视频特定的初始图。`messages.absolute` / `messages.delta` 分别列出原版和增量版的 `nonzero`（非零格次）、`units`（幅度绝对值之和）及 `packets`（每格按 4 单位一包向上取整）。文件本身为稠密张量，统计不代表磁盘节省、吞吐或能耗。保存的脉冲可还原计数图，使用时按视频特征管理。
