# R-016 长预算与校准候选筛查阶段记录

## 已完成且可复核

- 使用 N3 原缓存和同一切分，对种子 17 连续、ATan、全块双倍尺度及统计 MLP 完成 3,060 更新评分。训练回执沿用 `5b0998a8…f9ff06d9` 特征缓存，训练样本 19,560 条、校准样本 1,000 条、开发测试 17,484 个祖先组。原始权重与逐条预测留在云端 `runs/r016_temporal_20261210/independent_long_seed17_v1/`。
- 306 到 3,060 更新的种子 17 配对对照显示，宏 AUROC 的 ATan 预算效应为 +.0677，95% 祖先配对区间 [.0571,.0784]；全块双倍尺度预算效应为 +.1078 [.0969,.1180]。尺度相对 ATan 的差异随预算增加 +.0401 [.0309,.0494]。这是单训练种子、条件于 N3 开发祖先的区间。
- 3,060 更新时，全块双倍尺度相对 ATan 的宏 AUROC 差为 +.0160 [.0109,.0212]。最差生成来源 AUROC 为 .7127，对照 ATan .6908，差 +.0218，区间 [−.0152,.0511]。相对统计 MLP 的最差来源差为 −.0087 [−.0721,.0195]。在冻结于 1% 真实校准误报目标的阈值下，尺度臂实际误报 .878%、召回 29.43%，ATan 实际误报 .967%、召回 24.47%。阈值来自 N3 中 1,000 个按祖先独立、与训练和开发评估分开的 MSR-VTT 真实校准样本。该开发集证据尚不能替代跨训练种子验收或跨来源校准。
- OpenVid-HD 1,008 条候选与 N3 训练、校准、开发测试及 AIGVDBench 开发回执的筛查共比较 39,038 条可解码参考记录、39,350,304 个候选-参考对，没有指纹命中。另有 6 条 N3 开发视频未能按原流程解码，补测可解码画面也没有命中。历史 v1 两池共 4,471,488 对无命中。此规则只支持未发现该五帧感知哈希条件下的近重复，不能证明来源祖先独立。候选池内的两对相似片已暂缓使用，4,471,488 历史筛查及本轮跨池结果均未解封测试集。

## 未通过与仍缺证据

- 独立时序判决仍未通过验收。双倍尺度宏 AUROC 为 .8177，低于项目约 .85 的留出门槛；训练种子只有 17，最差来源区间跨零且相对统计 MLP 的点估计略低。现有 1% 和 5% 阈值基于独立的 N3 MSR-VTT 真实校准祖先，在同一真实来源家族上评估。
- 如需跨来源校准，OpenVid-HD 候选仅有测试片段名匹配和内容指纹筛查，官方源祖先与授权清单仍未闭合，且两组近似候选共 4 条继续排除。因此候选池目前不具备跨来源校准资格。
- 数据筛查通过的是内容哈希/感知近重复检查，祖先划分、几何/编码统一及本实验同片传播前后资格仍须各自核验。受控传播评测未启动。

## GenVideo 与 Kinetics 划分核查

- GenVideo-Val 压缩包回执确认真实侧为 10,000 条 MSR-VTT，另外 8,584 个媒体文件来自十个生成来源。回执在 [`val_full_complete.json`](genvideo_20261201/val_full_complete.json)，云端归档为 `data/genvideo_n3_20261201/upstream/GenVideo-Val.zip`。
- 云端 `upstream/val_inventory.json` 和 `val_selection.json` 记录的是 GenVideo-Val ZIP 成员与抽样选择。唯一 Kinetics 注释文件 `data/genvideo_n3_20261201/upstream/k400_train_annotations.csv`、分片路径 `k400_train_path.txt` 均明确为训练划分。扩展清单 `development_full/manifest_matched_3fps_9780_per_label.jsonl` 有 9,780 条 `train/kinetics400`，扩展回执另记 10,081 个经过验收的候选。
- 在主实例项目数据目录与回执中没有找到单独 Kinetics-400 验证集清单、验证下载路径或对应回执。当前真实校准/评估数据仍来自 MSR-VTT；已有 Kinetics/Pika 开发材料可用于原生帧机制诊断，但不能替代同域独立真实确认集。

## 已扩展的预算队列

短程 306 更新三种子诊断完成后，种子 17 长预算显示预算会改变比较结果。已据此启动种子 29、43 的连续、原 ATan、全块双倍尺度匹配训练，每臂 3,060 更新，种子 17 作为既有参照，保持同 N3 特征缓存和开发切分。云端执行目录为 `runs/r016_temporal_20261210/independent_long_seeds29_43_v1/`，队列脚本 SHA-256 为 `b42042f66bd4ba6f4218a3caca83a5f4f933fa82470f4f2ae53ccfafb293d904`。起跑时种子 29 连续臂已进入训练。该队列结果完成后才会形成三种子长预算配对区间。

训练时长参考种子 17 回执，连续约 1,427 秒、ATan 约 3,032 秒，单训练机按 GPU 锁顺序执行。种子 29、43 六臂预计需数小时，队列未申请实例扩容。

截至北京时间 2026-12-10 16:38，种子 29 的三臂均训练 3,060 更新并完成评分；种子 43 连续臂已完成并评分；种子 43 ATan 正在运行，日志最后记录 2,900/3,060 更新。之后还有种子 43 双倍尺度臂及三种子长预算配对分析。当前没有长预算三种子配对回执，也未据这组扩展结果更新验收结论。队列在此状态继续留云端运行。

## 来源与复现

- Git 分支 `r016/snn-temporal-diagnostics`，源代码基线 `58140b24ee599c9fd75ec42370d45a3e7293b5b8`。
- 长预算配对命令为 `python paired_head_auc.py independent_long_seed17_v1 independent_long_seed17_v1/paired.json --seeds 17`。阈值复核由该目录 `working_points.sh`、`verify.sh` 和 `checkpoint_probe.sh` 串联执行。
- 长预算文件及预测 SHA、逐臂训练回执、阈值与配对结果记录在云端 `runs/r016_temporal_20261210/independent_long_seed17_v1/`。跨池筛查输入清单哈希和判定摘要见 [`real_calibration_cross_pool_20261210.json`](real_calibration_cross_pool_20261210.json) 与 [`real_calibration_historical_screen_20261210.json`](real_calibration_historical_screen_20261210.json)。
- 正在运行的种子 29、43 长预算队列使用本地归档的 [`launch_full_budget_seed29_43.sh`](../../../../../research-code/snn_mast_baseline/launch_full_budget_seed29_43.sh)，其 SHA-256 与云端启动脚本相同，为 `b42042f66bd4ba6f4218a3caca83a5f4f933fa82470f4f2ae53ccfafb293d904`。
- 本地新增配对预算分析脚本 [`compare_seed17_training_budgets.py`](../../../../../research-code/snn_mast_baseline/compare_seed17_training_budgets.py)，通过语法编译和 `git diff --check`。逐条数据没有复制到本地。
