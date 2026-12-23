/goal

你负责 OPTIMIZATION / B11。把困难真片训练的下一次复验做成可执行、可否决的方案：检查保持复选频次但更换样本身份的对照能否排入原批次，验证真片误报约束实际覆盖谁。只用云端 CPU、已授权训练记录和合成数据。不等待 A，不训练模型。

在 ~/Research/worktrees/snn-optimization-b 的 snn/optimization-b 工作。git fetch origin 后，从 origin/master 读取 research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/。以用户提供的总控 SHA 为 release；若未另附，用首次新增本目录 ROUND.json 且父提交为 e6f7dc5744b6fd3fb5f30ad05caa3dc9717aa85c 的唯一提交，核在 origin/master 历史中。从该版本读 PLAN.md、ROUND.json 和上轮 REVIEW，按共同约定核本线 7e4221f、B10、B9、B6 训练输入。不要合入 master。只写本线 optimization_b 代码、optimization-b 记录、本线 STATE 和云端 opt_b/b11_control_dryrun_v1/<执行SHA>/。

1. 先提交推送协议、配置、实现和合成验收，核远端 SHA 后再上机。隐藏 GPU。复原 12 个端点的批次与选片记录。按曝光层固定换身份，用整数流构造复选对照 M，每步 2 槽、每端点 1,224 次，逐槽核对。先封存映射再读训练分数。无解给缺口，不换随机数。
2. 实现原 BCE、排序和固定真片约束 G 的有效批损失及微批梯度接口。用合成例核等价与负例；再用 B6 的训练 logits 重放 hard@D、random、M，报告 G 触发率、梯度占比及复选集中度。把静态诊断和 B9 累计频数分开，禁止更新权重或读取开发预测。
3. 交阶段 2B 的独立复验配置草案、材料准入检查器和缺件表。主比较 hard+G 对 random+G，同时保留 D、D+G、M+G 和连续臂，单列 W→H 相对 D 的召回和误报。不能用 989/993 或备用组代替独立面板。
4. 分开回答软件是否通过、严格对照是否可行、独立材料是否到位。交可复算命令、紧凑回执和一条下一建议；提交推送本线、核对 GitHub SHA。原始数据留云端，需扩容立即停并告知用户。不开训练、独立复验、传播或下一个 Goal。
