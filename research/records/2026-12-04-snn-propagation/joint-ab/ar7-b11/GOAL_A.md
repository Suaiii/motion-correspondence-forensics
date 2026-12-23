/goal

你负责 START / A-R7。回答：不清空膜电位、不改变当前输入和读出位置，只交换过去两个事件的先后，SNN 在相同误报下还能否稳定检出更多未见生成器视频？做到云端冻结推理、逐片独立复算、结果判断和 GitHub 回传。不等待 B，不训练。

在 ~/Research/worktrees/snn-mechanism-a 的 snn/mechanism-a 工作。git fetch origin 后，从 origin/master 读取 research/records/2026-12-04-snn-propagation/joint-ab/ar7-b11/。以用户提供的总控 SHA 为 release；若未另附，用首次新增本目录 ROUND.json 且父提交为 e6f7dc5744b6fd3fb5f30ad05caa3dc9717aa85c 的唯一提交，核在 origin/master 历史中。从该版本读 PLAN.md、ROUND.json 和上轮 REVIEW，按共同约定核本线 3f28d30、B4 D、A-R6 回执与服务器输入。不要合入 master。只写本线 mechanism_a 代码、mechanism-a 记录、本线 STATE 和云端 mech_a/ar7_prefix_v1/<执行SHA>/。

1. 先实现并合成验证 T0、N、Nlate、F。每个目标步从原始前缀独立重放，只改变过去的驱动顺序，不串步、不读取未来。先提交推送本线协议、配置和代码并核远端 SHA，再处理真实资料。
2. 仅在公共 GPU 锁下逐模型冻结推理。101 双方向、离散和连续先验 T0 原路、行号、BN、未动步与反事实重放；工程通过后完成 103/107。先封存激活剂量、门图尺度和饱和表，再看分数，不以效果更换条件。
3. 主量只看 T0−N 的等实测 5% FPR 未见宏召回；并报 T0 固定阈值的误报、召回、交换、去 103 及去任一整种子、993 和连续臂差中差。F−Nlate 仅比较同一位置的远近历史。按合同做 4,000 次配对重抽和独立复算。
4. 明确区分干预不足、尺度混杂、单种子驱动和可复现顺序线索。交紧凑表、复算命令、回执、结论和一条下一建议；提交推送本线、核对 GitHub SHA。原始材料留云端，需扩容立即停并告知用户。不开重训、传播、独立面板或下一个 Goal。
