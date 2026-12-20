# 2026-12-20 主线整合核验

主线起点 `d1eaf247`。总控 `r016/propagation-e2` 的 `fa45debd` 快进后合入 `snn/mechanism-a` 的 `aa588e1b` 和 `snn/optimization-b` 的 `1369935e`。三个分支去重后有 278 个旧主线未包含的提交，合并节点为 `4b2acec` 和 `d1704c7`。原分支不改。研究结论以[项目状态](../../../STATE.md)和[本轮诊断](../../../records/2026-12-20-transfer/README.md)为准。

本机主工作树外的四个工作树均无主线未包含的提交。旧工作树中的未跟踪 `PLAN_AFTER_CACHE_FIX_20261212.md` 与[已归档正文](../../../records/R-016-snn-robustness-plan-20261127/PLAN_AFTER_CACHE_FIX_20261212.md)仅状态和结项说明不同。保留原文件。未提交的本机工具记忆和含历史连接配置的 stash 保持隔离，不发布。未把旧任务表恢复为现行计划。

服务器根目录 `/root/autodl-tmp/cvpr27` 使用独立部署，根 Git HEAD 为 `server-cvpr27` 的 `d35c630`。按运行目录追溯实际执行版本。以下表格只对抽取的核心产物负责，未全量核对媒体、检查点或其他机器的未提交内容。旧研究回执位于 [12 月 4 日批次](../../../records/2026-12-04-snn-propagation/README.md)。旧路径相对 `runs/snn_ab_20261213_v1/`。

| 远端产物 | SHA-256 |
|---|---|
| opt_b/b4_cross_render_v1/result.json | `914c6303673aee855bfafc2c4b152db5b02bfd1e8c49329d5bc3c9bca38afb03` |
| mech_a/ar2_transfer_codec_v1/results.json | `3a995b14eaad02d5ace71cfeba91e4043b681b01227315b83082d092e5a52808` |
| opt_b/b6_frozen_transfer_probe_v1/analysis.json | `e2971440f1216fbcc3e17960e47296ac254cae41bf6e018265912f9500ec958f` |
| mech_a/ar4_gate_neighborhood_v1/analysis.json | `2f3c8dfb615098f2a82183651a54a4a1b46a691e3275317d899088045602c89a` |
| opt_b/b8_screen_replay_v1/full-screen-03/results/full-screen-receipt.json | `e247e2651b3b2edeba2d4df1539c2b4c46db9980d547736d54e26d11e4c25ac8` |
| opt_b/b8_screen_replay_v1/attempt-07-cpu-diagnostic/results/cpu-residual-diagnostic.json | `eb7f8bb3291db3f5fb198b21546e20f6ad36f940496d5b709a4591eeb78eb66c` |

下面是本轮新增的独立目录，路径相对项目根。未覆盖历史运行。服务实测于北京时间 21:16，盲审 0/747，GPU 占用 0 MiB。只使用 CPU，实例实际计费与历史预算余额未核实。

| 远端产物 | 执行提交 | SHA-256 |
|---|---|---|
| runs/transfer_real_residual_20261220_v1/result.json | `6b5cc58` | `4818a4ec0035643e912959ea39d68b1a1c8932391c0ae681933b2f800aafe3b5` |
| runs/transfer_event_lag_20261220_v1/input_result.json | `5255c8b` | `34ca8efd89bdd44b7d07095614cb0af318f6bb9f9835c8752d8bb03702f011d7` |
| runs/transfer_amplitude_audit_20261220_v1/audit.json | `70acbba` | `cb5ddf626ebc9c529f65a409e9c0aaaac91800c541a7b548d13d69227eaf2cfb` |

第一批 `git archive` 随本机设置使用 CRLF，回执的代码和配置哈希经 Git 对象 LF 转 CRLF 后逐一匹配。后两批显式使用 `core.autocrlf=false`。检查仓库回执时以 Git blob 的原始字节为准。本机基础 Python 加载 NumPy 矩阵运算和 PyTorch DLL 异常，新数值测试在 `osn_video2` 下完成，服务器使用其既有 Python。
