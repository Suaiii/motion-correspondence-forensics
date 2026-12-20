# B8 attempt-05 调度隔离失误 · 2026-12-18

attempt-05 目录的预运行封签正确，但启动时实际复制的两个脚本仍将全局 `RUN` 常量指向 `attempt-04`。因此：

- CPU 筛查读取到 attempt-04 已有的 `pilot-media/`，在生成新候选前因 `mkdir(exist_ok=False)` 退出；没有改写候选输出。
- 输入回放公共 helper 成功获得 GPU 锁，并在 attempt-04 输出路径写出一次 B8 输入报告。此输出与 attempt-04 既有诊断文件发生覆盖风险，**不作为正式 attempt-05 回执**；该输入回放数据本身只作开发诊断，attempt-05 未封签其目标代码副本。
- GPU 子进程退出，公共文件锁由 OS 释放。无 detector scores、训练或权重更新。

发现后立即停止，不启动 CPU/GPU 新作业。attempt-06 修复后将核对每个脚本 `RUN` 路径与目录/回执的 `run_id` 一致，并在启动前对比 staged script hashes，确保 attempt-04/05 目录不再被访问。
