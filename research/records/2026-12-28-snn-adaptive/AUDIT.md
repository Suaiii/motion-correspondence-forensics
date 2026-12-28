# 12 月 25 日已训 LIF 只读检查｜2026-12-28

**限定旧训练切片，事后诊断。** 读取[原回执](../2026-12-25-snn-event-coding/control/train_a.json) `2138ca1` 的 SD、SF 末轮三个种子。已见六份检查点七路 τ、阈值与初值相差不到 0.5%；追加一个冻结回放，检查差异是否传到输出。无新训练、不看校准及开发指标、不作选型。协议及参数固定在 [audit_previous.py](audit_previous.py)。

按 `SHA256('lif-audit-v1|'+sample_id)` 升序各取 16 条 K400、Pika 原片训练样本，同批 CPU FP32 eval。核验代码、输入、权重摘要。保持所有其他权重和 BN 状态，将七路 τ 和阈值一起恢复为 2 和 1。比较 t=1…7 输入神经元输出改变比例与绝对差均值，整片 logit 绝对差均值、最大值和原分数总体标准差。包含投影后填充位置；连续分量的非零差比例不等于离散换档率。不能解释为从头固定参数的训练效果或开发集召回。

在服务器用项目环境 Python，读 `snn_event_20261225_v1` 根目录，标准输入为上述 `train_a.json`，输出仅聚合统计：

```bash
python -B audit_previous.py /root/autodl-tmp/cvpr27/runs/snn_event_20261225_v1 < train_a.json
```
