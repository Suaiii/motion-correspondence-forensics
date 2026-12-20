# B8 attempt-02 失败现场 · 2026-12-17

## 结果

attempt-02 在候选生成和汇总写盘前停止，**没有候选并集、阴阳性控制结果或输入回放报告**。24 个构造控制和 96 条干扰项签名已处理；固定 15 行输入完成 CUDA 特征前向，但逐路像素逐位比较在跨设备 tensor 上直接调用 `torch.equal`，导致结果序列化前退出。保留全部 attempt-02 产物，attempt-03 使用独立目录。

## 身份与现场

- 运行号：`b8_screen_replay_v1/attempt-02`。
- 使用提交：`35dac9f800c55515671bb03e23b226b603f4ccda`。
- 内容审计在取 N3 query embedding 时读错多时刻字段名，访问 `multitime_signature`；query 记录字段为 `multitime_hashes`。该错误发生在写盲态候选输入前。
- 输入回放使用公共 `gpu-exec`，锁定 GPU 后完成所选 N3/B4 特征回放；同设备逐位像素核对时因 CPU/CUDA tensor 位于不同设备而抛错。没有写 `input-replay.json`，没有计算真假 detector score、训练或更新权重。
- 两个远端进程均已退出。公共 helper 用文件锁并将锁文件描述符交给子进程；失败进程退出后锁由 OS 释放。
- attempt-02 目录内保留 `support/`、`pilot-media/`、`commit`、`pre-run.json`；不删除或覆写。

## 修复与重跑

N3 query embedding 现在显式带缓存原始全局行号；像素逐位核对先把两侧 tensor 转至 CPU；attempt-03 另有独立输出目录。协议、样本种子和门槛未改变。attempt-03 运行回执记录所用提交 SHA。
