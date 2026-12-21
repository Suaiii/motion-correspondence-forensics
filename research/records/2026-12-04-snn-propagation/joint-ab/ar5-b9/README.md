# A-R5 与 B9 的共同入口

**已采用，等用户分别手动发起。** 这是原 SNN 传播研究里接在 [14aa9f1 复盘](../../../2026-12-21-transfer-controls/SYNTHESIS_20261221.md)之后的一轮开发筛查。当前完成的是旧基线对账。两条线都还没有新模型成绩。

- [共同计划与判据](PLAN.md) · [机器可读合同](ROUND.json)
- [给 START 的 A-R5](GOAL_A.md) 只改变历史膜电位的读取位置。
- [给 OPTIMIZATION 的 B9](GOAL_B.md) 只改变训练时对高分真片的排序约束。
- [原始训练合同](../../optimization-b/B4_CONTRACT.json) · [旧资源路径及哈希](../ROUND_TRANSFER_20261215.json) · [历史基线](B4_D_REFERENCE.json) · [云端复核](CLOUD_CHECK.json)
- [结构检查](check_b4_structure.py) · [合成输出](synthetic_output.txt)。用固定版本的随机初始化模型，移动弱刺激在同格和理想对齐下分别发放 0 和 6 次，静止刺激则是 6 和 0。仅证明状态位置能改变放电，未证明真假收益。

在本目录本地运行 `python3 -B baseline.py | diff -u B4_D_REFERENCE.json -`。该脚本只筛选已归档的 B4 逐种子表和回执。云端保持目录层级，带上父目录的 ROUND_TRANSFER_20261215.json，运行 `/root/miniconda3/bin/python -B check_cloud.py`。已检查 12 个 D 端点的回执、权重与预测共 36 个文件，并从逐片原始分数核对 989/993 的误报、同域和未见召回共 72 个值。没有重做推理。开跑的 agent 仍需核对实际环境和模型回放。
