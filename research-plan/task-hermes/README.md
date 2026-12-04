# 本地任务工具

当前配置版本 `cvpr27-20261018-context-reset`：0 项任务、0 个里程碑，提醒禁用。旧 116 项任务及提醒状态已存入 [清理归档](../archive/context-reset-20261018/README.md)，未重写历史验收。

在仓库根运行：

```sh
python3 research-plan/task-hermes/board.py validate
python3 research-plan/task-hermes/board.py next
python3 research-plan/task-hermes/board.py export
python3 research-plan/task-hermes/milestones.py check
```

`next`/`export` 当前无工作包，`check` 无通知。工具保留供以后明确建立工作包时使用；不因队列为空自动补充。`ack` 只用于实际已发送的提醒，不凭检查生成回执。

这些文件仅控制本地队列；不代表已停止外部自动化、其他会话或远程进程。当前运行状态见 [STATE](../../research/projects/motion-forensics/STATE.md)。
