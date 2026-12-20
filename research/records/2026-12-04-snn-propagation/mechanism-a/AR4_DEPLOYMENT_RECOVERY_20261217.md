# A-R4 部署准入路径恢复 · 2026-12-17

## 部署与准入检查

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

前三次尝试均发生在样本准入、评分读取及 GPU 申请前。第四次部署封存快照时，在移动一个不存在的可选摘要文件处退出，未运行准入。第五次准入到达跨分区检查，发现全量开发集和训练集共享 4 个实际字节一致的媒体哈希；这些开发祖先都不属于预注册的 989/993 面板。进一步只读复核证实训练、校准和所选面板在 `ancestor_id`、`sample_id` 及三个源哈希字段上均无交集。

第五次停止是全量开发集哈希检查超出了本任务实际暴露的开发面板范围。完整证据和所选面板哈希隔离结果见[输入准入核验](AR4_DATA_QUALIFICATION_20261217.md)与[机器回执](AR4_DATA_QUALIFICATION_20261217.json)。已将准入改为严格检查实际纳入的 989/993 行，并在准入回执中记录且重哈希验证所有面板外重复；不删行、不变更面板。

代码复查还发现原准入回执把 993 面板的全局缓存行号误写成仅两个生成器角色，并且分析器会把全局行号直接当作排序后开发数组下标。已修正为保存完整 2,979 行开发顺序、同时封存每个面板到该顺序的局部行位置；添加合成行序回归检查。该问题在首对模型评分之前由代码检查拦截。

完整准入进一步发现训练调用日志只包含成功退出、GPU UUID 与时间，没有 `visits` 字段。准入代码改为分别核对逐行 schedule 总访问数、完成回执、checkpoint 的 step/visit/模型身份元数据，并只要求调用回执中的每次运行都成功且有 GPU UUID；不会把日志中不存在的访问数当作证据。checkpoint 元数据用 CPU 逐一读取，不申请 GPU。

云端首版、源码路径修正版和配置路径修正版分别保留在
`snapshot/attempt-c3e0939/`、`snapshot/attempt-fd89fec/` 和
`snapshot/attempt-9259a29/`。后续快照与失败回执均留在同一 A-R4 新目录下。
准入检查没有申请 GPU、载入权重、读取分数或生成 cell；只读数据资格核验也没有改动既有输入。
后续执行版本须采用新的完整代码 SHA。

## 当前状态

在修正 B4 日志字段前，祖先/样本隔离及所选面板源哈希已通过只读核验，但 B4 模型和实际访问记录尚未完整准入。面板外的 4 组相同媒体保留在回执里。随后新增全局到局部行序测试；10 项合成测试、静态编译和 diff 检查通过，代码提交并推送后重新运行了完整准入。

## 完整只读准入通过

修订版 `979cce5ab665baec034589f903a094cee1a31fec` 已通过完整准入：56 个 B4 D 端点身份、612 步与 38,560 次访问、逐行 schedule、checkpoint step/visit/模型身份、成功 GPU 调用回执、校准/面板行号、媒体哈希隔离及有序权重摘要均核对通过。checkpoint 只在 CPU 读取元数据，未申请 GPU。

实际云端运行 SHA 与 B4 代码快照逐文件匹配：A 线程序和轻量配置/判读 13 个文件零差异，B4 源码 28 个文件及冻结训练依赖 103 个文件均与只读源完全一致。准入回执 `input-admission.json` SHA-256 为 `e28c9c54a3162f1657672c5f1fad1a0766ddd42807c8eacaf363c18ed3e835e6`。云端余量约 75.3 GB。没有生成 cell 或队列回执；首批种子 101 四端点评分尚未启动。

完整准入后新增队列的 `--pilot-only` 两阶段入口：首批通过后单独封存 `pilot-admission.json` 与 `pilot-exit.json`，暂停后再启动余下 52 个端点。完整队列会核对并复用首批封签，不覆盖首批回执；合成恢复检查确认相同端点回执可复用，任何分数、判决或门图重建差异都会拒绝。该队列调整提交前尚未申请 GPU。

## 首个 pilot 启动错误

`--pilot-only` 已推送并启动。首个 H / i1d1 提取先因残留字段名 `training_direction` 退出；修复后再次前向并封签成功，但队列校验把 4,177 行首维错写成 3,777，导致仍停在同一端点。NPZ 和 receipt 均完整、原 O 回放零差、阈值零翻转、门图统计重建零差；该 cell 将安全复用。两次日志、失败回执和证据哈希见[pilot 运行回执](AR4_PILOT_RUNTIME_20261217.md)。门图维度常量已改为按训练、校准与开发行之和计算，提交推送后从首个端点恢复，随后只跑剩余三个 pilot cell。

修复后 4 个 seed-101 端点全部通过 pilot：原 O logit 最大差不超过 `2.39e−7`，校准与开发的 1%/5% 判决均零翻转，门图统计重建差均为零，模式和 BN 状态校验通过。结果封存在云端 `pilot-admission.json`，SHA-256 `5793954c644a4f11375c2b880f1ba9a216c05adf8d2e6dd03ed6b09a5768e983`；`pilot-exit.json` SHA-256 `9c302b525c5e55292316fe6865122c687e8bf3adaf7a2381402b13259ddf7e4b`。本地阶段回执见[AR4_PILOT_ADMISSION_20261217.json](AR4_PILOT_ADMISSION_20261217.json)。队列已按设计停在 pilot 之后；剩余 52 个 cell 尚未启动。

完整队列复核并复用了四个已封签 pilot 后，仅启动 `103-H-i1d1-D`。该端点的 O replay 最大差 `1.7237663e−4` 超出 `1e−5`；队列按预注册门槛停止，阈值翻转检查未执行，未生成该 cell。剩余 51 个端点未启动。具体代码、日志哈希、锁释放及诊断停止方案见[严格 replay 停止记录](AR4_REPLAY_GATE_20261217.md)。

一次只读对照发现正常诊断/非诊断前向均与参考 O 精确一致；错误来自初版 extractor 将 798 行训练块与 400 行校准块连续合批，导致跨分区 batch。该实现已修为每个分区独立切 batch。旧 pilot cell 和封签会保留在云端命名归档中；在同一固定面板下重新生成并复核四个 seed-101 cell 前，不运行任何其余端点。

分区独立切批版本 `12ba1e7a7bcffd49ce34e5da4289105e0b993d27` 重新生成了四个 seed-101 pilot cell；四个 O logit 最大差、双阈值翻转及门图三统计重建差均为零。新回执在 `AR4_PILOT_ADMISSION_BATCHWISE_20261217.json`，云端 `pilot-admission.json` SHA-256 为 `96d6f0f39d20519eefce54a7c023a1cda20dc0ffaae4933fae077a8795a7881e`。mixed-batch pilot 原始文件已保留在 `attempt-mixed-batch-5deed4f/`。当前只开放全量 52 cell 队列，尚未启动。
