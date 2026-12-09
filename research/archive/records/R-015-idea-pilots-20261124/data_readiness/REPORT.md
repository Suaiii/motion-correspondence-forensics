# 独立开发数据就绪核验（2026-11-25）

独立于下载实现，远端 `runs/prelim_data_readiness_20261125/audit.py` 对1000个开发文件重算SHA256、CRC32、长度并以2并发、单线程ffprobe逐帧扫描。1000/1000通过；整数PTS完整且严格递增。未访问最终封存视频，未运行检测器/训练/GPU。

候选CSV SHA与test.jsonl SHA均匹配receipt。全2000行/828来源重新排除，恰为原3条；Real600及Hunyuan/Wan各200均逐项匹配官方顺序前N合格项。与全部训练候选来源交集0。SHA相同内容重复0（不等价于感知近重复不存在）。600真实对应596来源；两生成臂各200文件/199来源，共用同一批video_id，均有真实配对。不同版本/同源片段不可计为独立样本。

| 臂 | 原生帧数 | fps | 尺寸 | time_base |
|---|---:|---:|---|---|
| Hunyuan | 33（全部） | 24 | 960×544 | 1/12288 |
| Wan | 81（全部） | 16 | 832×480 | 1/16384 |
| Real | 80–1602 | 多种，详远端规格 | 599条1920×1080、1条1916×1080 | 多种 |

Hunyuan PTS跨度仅1.333秒，无法提供49个16fps唯一原生帧（3秒跨度）；输入合同由P0明确处理，不能静默循环/插值/重复。规格及全PTS在远端 `NATIVE_SPEC.json`、`media_audit.json`。

G1原CSV为29条历史行（eligible24、out_of_scope3、pending2），执行须筛选eligible。29文件独立重算SHA全匹配；仅24个eligible机器清单已写远端 `anchors24.json`，既有原生核验回执复制到 `existing_native_receipts/`。本次没有完成独立视觉标签复核，不将第一审等同双审通过。

P3候选划分先写规则，再按SHA256(`prelim-p3-v1|source_id`)排序596来源，前298 calibration、其余298 evaluation；所有同源版本随组。清单 `p3_candidate_split.json`：calibration真实299、各生成90；evaluation真实301、各生成110。阈值只用calibration真实；生成calibration预留、不用于报告evaluation。仅为不挑结果候选，不冻结或改变实验输入合同。约298独立真实来源无法精确标定1% FPR，须报告二项/来源聚类不确定性，不能靠同源帧或衍生操作扩大分母。

远端产物还包括 `selection_independent.json`、`anchor_sha_audit.json`、`SUMMARY.json`、预写`SPLIT_RULE.md`。所有大结果留服务器。本地仅保留本紧凑报告。缺口：视觉双审、P0输入合同、商业生成来源映射和独立最终真实对照，不以KIVI/Open-Seedance补开发覆盖。
