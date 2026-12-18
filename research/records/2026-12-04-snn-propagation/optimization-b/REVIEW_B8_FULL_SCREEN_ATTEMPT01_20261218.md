# B8 full-screen-01 独立复算失败 · 2026-12-18

**状态：退出码 1；保留运行现场，不得覆盖或重启此目录。** 预运行检查通过，云端 pilot receipt、冻结资产、源码/配置 SHA 均匹配。全量生成了 N3 19,560 条和当前目标 4,597 条首窗/扩展窗签名；主路由构建循环完成 19,560 个 query。独立复算启动时在 `_direct_pairs` 读取不存在的 `row["lineage_tokens"]`，但签名记录实际保留的是 `identity_fields`，因此在任何路由/并集独立比较、人工候选图导出和回执写入前抛出 `KeyError`。

这是程序实现失败，不是 pilot 门槛失败。不得将已完成的主路由视为经过独立核验；本运行无候选并集科学结果、无全库审阅样本、无最终回执。目录 `runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/full-screen-01/` 的签名、pre-run、日志和退出码均保留只读，不回收、不续写。

失败时 B8 根累计约 84.2 MB，云盘余量约 74.1 GB，未触发资源停止线。进程退出码 `1`，日志末端为独立 verifier 的 `KeyError: 'lineage_tokens'`。完整签名文件 SHA-256：`n3-signatures.jsonl` `b5fd368a6faf7da01e9e9ca87048a8dc183c86ee23c7544f51aec4b97fcb4be9`；`current-signatures.jsonl` `5156c1af3d701f564a2f13b8cac6974b366448c329592e7963a7e73595b01ed6`；`pre-run.json` `e2811039cce315084ba535ac313d6ac40b8ad6eea01b0b01ae8009bb84560a99`。这些部分文件仅用于故障审计，full-screen-02 不得引用或复用。未请求 GPU；没有 detector scores、训练、权重更新或批量下载。

修复在 `b8_full_screen_verify.py` 中从 `identity_fields` 独立生成规范化 lineage tokens，并加上不含预计算 token 字段的 route-rebuild 回归测试。18 项 B8 单测和语法检查通过。按“不覆盖旧运行”的冻结规则，新 attempt 用 `full-screen-02`、新配置和新源码 SHA；不得把本次主路由结果复用作新运行输入。
