# 2026-10-18 上下文清理归档

依据用户“处理旧信息与旧 plan”的要求，保存清理前 18 个文件的原字节，共 665318 字节。完整路径、大小、SHA-256 及仓库基线见 [manifest.json](manifest.json)；原件位于 `files/<原路径>.snapshot`。`.snapshot` 扩展避免旧 AGENTS 被当作当前指令。

包含旧 WORK_PLAN、536178 字节的 project.json（116 项任务）、入口、角色、持续派发规则、提醒状态与本轮清理前的沟通文件。快照保存当时内容，不把 done/fail 改成新状态。

本目录仅为历史追溯。旧“当前”声明、会话 ID、端点、自动补队列和心跳授权不具备现行指令效力。恢复研究请回 [当前状态](../../../research/projects/motion-forensics/STATE.md)。

实验报告、代码和结果仍保留原路径；仅按任务引用读取。`server_connection.json` 等历史连接记录未经实时核实，不可据此认定当前可用实例。
