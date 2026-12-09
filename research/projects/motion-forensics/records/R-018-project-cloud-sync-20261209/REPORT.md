# 三端同步与执行入口核验

日期：2026-12-09，Asia/Shanghai。用户授权同步GitHub及服务器最新进展，并保存服务器连接入口。

## 结果

实际本地项目已迁至 /Users/apple/Research/CVPR2027/motion-correspondence-forensics。操作前本地与origin/master同为f677db6，工作树干净。

密码SSH连接48643成功。云端Git HEAD为d35c630，tracked无修改。上次记录的66个文件全部存在且SHA一致。扫描research-code、runs、research、research-plan中173794个文件；对源码和文本记录类型按12/04核验时刻筛选，没有新增修改项。排除了缓存、环境等目录，未重新读取视频或重跑训练，结论限定于扫描范围及既有文件对账。

GPU为RTX 3080 Ti，显存0 MiB、利用率0%、无计算进程；数据盘剩余18551455744字节。以上是瞬时观测。N3和其他实验结果沿用12/04核实状态，不宣称新增科学结果。原始观察与66文件哈希见CLOUD_AUDIT.json。

## 同步方式

顶层AGENTS及仓库AGENTS已写入当前端点与本地位置。密码由用户授权保存于仓库外本机权限600的凭据文件，仅入口引用路径；不进入Git或服务器快照。

本次发布连接入口、状态更新及核验回执。云端实验checkout保留原状；以独立Git归档快照保存本次发布内容，路径与SHA另见SERVER_SNAPSHOT.json。GitHub、本地提交与快照的对应通过快照中的源提交和归档SHA验证。
