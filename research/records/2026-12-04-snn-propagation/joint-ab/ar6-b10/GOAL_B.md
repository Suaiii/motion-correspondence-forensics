/goal

你负责 OPTIMIZATION / B10。完成阶段 0B：用 B9 的真实选片记录和逐片分数，判断困难真片选择相对随机排序是否改善低误报排序、W 训练方向的误报由谁引入。做到云端 CPU 复算、归因诊断、核验和回传结论。无需等待 A。不训练、不占 GPU。

在 ~/Research/worktrees/snn-optimization-b 的 snn/optimization-b 工作。按同目录 PLAN.md、ROUND.json 的交接规则锁定总控版本，核对本线 f9b885b 及云端 opt_b/b9_tail_v2。仅写 research-code/snn_mast_baseline/optimization_b/、research/records/2026-12-04-snn-propagation/optimization-b/ 和云端 opt_b/b10_tail_audit_v1/ 新目录。先提交推送本线预注册、配置、实现和合成测试并核实远端 SHA。只读旧产物，不启动旧队列。

1. 验 12 个 B4 D 和 24 个 B9 端点。按全局行号从 scores.npz 独立复算 hard−D、random−D、hard−random 的固定工作点、等误报和配对区间。主诊断为 989 上 SNN 等实测 5% FPR 的 hard−random 未见宏召回差，必须拆方向、种子和连续臂。
2. 从 selection.json 重建 399 真片的累计入选频率，补全零次，按实际曝光校正。与同批 random 比集中度、跨种子重合和原头训练难度。用 B6 封签的 O 分数核对训练侧，不能把累计计数当逐步轨迹，不能把训练片与开发误报直接连接。
3. 在开发真片上交叉统计 D、random、hard 的八种判决模式和跨种子重复。解释 W 方向相对 D 的净新增误报为何为 +32 与 +23，量化共同与各自误报；同步列出未见假片找回与新漏。回答固定阈值增益在相同误报下保留多少，重抽校准或去掉某个种子是否改判。
4. 按 PLAN 给出唯一下一建议与推翻条件。提交紧凑表、独立复算命令、回执及本线 STATE.md，推送本线并验证远端 SHA。需扩容立即停并告知用户。不得修改损失、阈值或数据，不能启动复训、独立复验或新 Goal。
