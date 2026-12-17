# A-R4 部署准入路径恢复 · 2026-12-17

## 首次部署失败

预注册与代码提交 `c3e0939ca08afcfeb4c92a1e356bd317b83cfe65` 已推送后，将脚本、配置和只读 B4 依赖部署至唯一新目录
`runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1/`。只读准入在导入阶段退出 1：
`ModuleNotFoundError: No module named 'b3_train'`。

检查确认 B4 的 `frozen-trainer` 是符号链接，指向 `b3_coverage_484_v2/frozen-trainer`；
它包含冻结训练依赖，但不含 B4 本轮的 `b3_train.py` 和 `b4_protocol.py`。这两个模块实际位于
只读 B4 目录 `research-code/snn_mast_baseline/optimization_b/`。首个准入在写入数据准入回执、
读取模型分数或申请 GPU 前即失败；没有产出 cell、分数或权重，也没有运行任何训练。

## 修复与保留

修复版将 B4 本轮源码目录与符号链接所指的冻结依赖分别复制到 A-R4 新目录快照；
导入顺序先读本轮 B4 源码，再读冻结依赖。`ar4_admit.py` 显式要求源码目录存在；
`ar4_extract.py` 从这两个不可变快照加载模块。原 B4 源文件和链接均只读。

第二次准入发现 B4 合同将方向记录为 `train_to_test`，A-R4 首版误读为不存在的
`training_direction` 字段，并退出 `KeyError`。第三次检查到 B4 配置和合同只在 B4
运行目录的 `research/records/.../optimization-b/` 中，脚本原先误指向项目根 `research/`
并退出 `FileNotFoundError`。已修正为从只读 B4 运行目录读取。

三次尝试均发生在样本准入、评分读取及 GPU 申请前，没有写 `input-admission.json`、cell、
分数或权重。脚本现在检查合同中的 HunyuanVideo↔Wan2.1 实际映射，并从同一 B4 运行目录读取
配置和合同。

云端首版快照保留在 `snapshot/attempt-c3e0939/`；第二版保留在
`snapshot/attempt-fd89fec/`，各自附失败回执。后续修复代码采用新提交与完整代码 SHA。
继续使用原运行编号是因为两次都发生在准入和 GPU 推理前，且未产生可被科学分析复用的数据。
若输入准入、原头回放、门图重建或任何后续科学门槛失败，按主方案立即停止，不重跑覆盖既有产物。

## 当前状态

截至本记录，尚未通过数据准入、尚未读取模型、尚未申请 GPU。第四版修复需先完成本地静态检查、
9 项合成测试和 GitHub 推送；之后才复核云端快照哈希及磁盘余量并重试只读准入。
