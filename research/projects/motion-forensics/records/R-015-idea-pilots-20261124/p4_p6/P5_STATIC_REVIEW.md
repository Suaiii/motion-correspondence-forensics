# P5独立静态审查

2026-11-25，读取PROTOCOL.md/run.py，未运行正式训练。

train-only标准化、24来源5fold及O/V同组、无标签固定随机投影均未见跨测试泄漏。Spike为0/1硬前向、有限代理梯度，Resonate同时赋值使用旧u/v，实部减阈值reset与书面公式一致。参数/算力不等声明正确；模型简化程度不能支持完整SNN创新判断。

需运行前修复两项：
1. Comb在49帧非整周期上不去均值，恒定输入也投影到周期4/8的非零幅值。应先时间中心化再sin/cos投影，补恒定序列幅值近零selfcheck；否则不能把额外静态均值复制解释为周期信息。
2. 断点恢复只核code/projection hash，未核feature SHA/protocol/source folds；换输入时会跳过旧结果。应绑定完整INPUT_RECEIPT指纹到每结果并核验，避免旧输出混入新数据。

尚未看到OOF合并/来源bootstrap统计代码，因此合同中的2000次CI与paired Mean差暂仅预注册。后续检查每来源恰一次OOF、同seed/kind/fold完整性、同源联合重采样、跨fold评分尺度及fold级AUC。当前selfcheck只核proj.weight梯度，建议补head/GRU参数有限梯度与固定输入脉冲率非退化读数；这不替代真实数据状态记录。

修复复核：已重新读取更新run.py，periodic_amplitude明确时间中心化，Comb调用之并新增恒定/正弦selfcheck；完整metadata（含输入特征SHA、protocol/code/Torch/projection）指纹绑定每条结果，已有INPUT_RECEIPT严格等值比较、不覆盖。上述两阻塞项解除；正式训练仍以前置selfcheck成功及后续统计脚本审核为边界。

统计脚本复核：summarize.py的同source联合O/V重采样、所有读出共用权重、kind−Mean配对delta、2000次percentile区间、每fold AUC和跨fold标度限制正确，完整48 O/V唯一性与全结果fingerprint断言有效。未见统计阻塞项。建议额外断言fits内fold/seed/kind与文件路径一致、跨kind同source fold一致，防产物手工搬动；现run自动产物并无实际不一致证据。区间不含重新训练波动，不能当总体泛化保证。

实际产物审查：24对O/V特征均不相同，RMSE .00443–.06088，帧平均cos .96395–.99974；90fits完整。提取脚本O/V路径循环、crop/归一化一致，未见互换。训练loss多数.688–.694（leaky范围.6797–.6956），因此本预算训练侧也弱分开，OOF近chance不能单独归因泛化失败。基础语义CLS与32D投影可能削弱信号仅属竞争解释，不能当已证实因果；需固定正对照检验训练响应。远端P5_ACTUAL_AUDIT.json保留逐来源差异与loss范围。未独立重跑DINO神经前向。
