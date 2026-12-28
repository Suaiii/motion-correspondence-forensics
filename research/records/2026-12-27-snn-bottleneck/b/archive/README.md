# B 线初版实现存档

[正式实验](../EXECUTION.md)使用 `control/input2`，先对齐像素结构再计算帧间差异。复核正式结果请读[正式配置](../config.json)、[运动提取](../../../../../research-code/snn_mast_baseline/event_control/input_motion.py)和[主表](../../result_native.json)。

这里的 [run.py](run.py) 和 [config.json](config.json) 原样保留自 `snn/input-b-20261227` 的 `82b45c3`。`a065ee2` 按[初稿](../PROTOCOL.md)移动已求差的格点，在转码清单检查时停止。`82b45c3` 修订了转码文件查找和位移记录，沿用初稿的位移操作。这份代码仅供回查，不能用于重建正式训练结果。
