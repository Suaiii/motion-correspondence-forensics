# 数据清单｜只读元数据

本批从旧 `research-plan/artifacts/cvpr27/metadata/` 移入 5 份清单和 5 份同名 `.receipt.json`，已核对字节数与 SHA-256。上游原路径、版本在回执中。这里只有索引，不能据此判定已下载媒体或可用的独立样本数。

| [AIGVDBench](AIGVDBench/) `bf48acaa49` | 总行数 | 文件名符合项目规则 | 来源前缀去重 |
|---|---:|---:|---:|
| `Split_train.jsonl` | 14,000 | 13,997 | 12,952 |
| `Split_val.jsonl` | 3,000 | 2,999 | 2,951 |
| `Split_test.jsonl` | 3,000 | 3,000 | 2,953 |

2026-12-24 使用[原划分器](../../../research-code/snn_mast_baseline/plan_aigvdb_native_holdout.py)的 `VIDEO_NAME.fullmatch` 对 `Video_id` 取第 1 组。train 与 val 交集 446，两者并集与 test 交集 474，与[冻结回执](../../records/R-016-snn-robustness-plan-20261127/AIGVDB_NATIVE_HOLDOUT_PLAN_20261210.json)一致。排除全部 test 后，train 与 val 合计还有 **14,983 个来源前缀待查**。未匹配的 4 行单独隔离。下一步先排历史使用、核对媒体成员及内容重叠，再决定分配；不要重开 test 备用来源。

[GenVidBench](GenVidBench/) `701cafb6f9` 仅有两份 Pair 标签及回执。它与 GenVideo、AIGVDBench 不同，不混用来源键或分母。
