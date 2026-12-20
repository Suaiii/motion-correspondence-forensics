# B8 全库筛查修订预注册 · full-screen-02 · 2026-12-18

**状态：冻结，待代码快照提交后运行。** `full-screen-01` 于完整签名和主路由后，在独立复算前因 verifier schema 错误退出。原目录和证据只读保留，见 [attempt-01 复盘](REVIEW_B8_FULL_SCREEN_ATTEMPT01_20261218.md)。本次修复只让 verifier 从身份字段独立派生 lineage tokens，并增加回归测试；检索算法、阈值、数据、样本、控制、资源限额均不变。不得复用 attempt-01 中间签名或任何路由结果，full-screen-02 从完整冻结源重新开始。

## 冻结设计

- 运行号 `b8_screen_replay_v1/full-screen-02`；云端新目录 `runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1/full-screen-02/`，产物仅写其 `results/`。预注册、配置、源码及 `commit` 封存在该新目录；full-screen-01 与 attempt-01–06 保持只读。
- 内容库仍为 N3 `train/original` 19,560 queries / 19,560 unique ancestors，以及当前缓存完整 4,597 targets（train 1,197、calibration 400、development 3,000）；运行时重新核验冻结资产 SHA 与每个分母。
- 每个 query 对全部当前目标取 cosine top-50，不设截断，分数降序并按固定缓存行升序破同分；预期恰为 978,000 对。另独立生成直接 lineage、媒体 SHA、全量首窗 Hamming 与全量首窗 cosine 路由；逐路由、并集及 SHA 必须与独立复建相等。
- 对完整候选并集逐对重算严格递增多时刻匹配；保留分训练/校准/开发的路由与有效覆盖分母、旧 21,050 对携带数、独立多时刻命中及失败原因。旧队列不删、不续写、不重审。
- 从候选并集内按冻结哈希选 200 个 hard negatives，从并集外按冻结哈希选 200 个 external negatives；均排除旧候选与旧阴性。有效池不足 200 时报告并阻止放行，不补抽。公共盲审 CSV 混排两组、不暴露类别；答案键只留云端 `truth-private/`。
- 新增实质候选全部生成盲审图并由人工结合并排原片/邻近运动复核；高可信首窗、直接同源或 SHA 命中不能因扩展窗失败静默删除。发现跨 split 同源、覆盖不明或无法排除候选则停止，不放行初始化。

## 执行门

- 前置 receipt 固定为 attempt-06 `pilot-audit.json`，SHA-256 `81d98d27ba0fb9c2bd40d96fee6f5de27176c907d94e4ed5ac9c1eb377ddb88d`，`pilot_pass=true`，200/200 外部阴性有效且多时刻误标为 0。候选内 200 条 pilot 难负例盲核尚未填，但不属于 pilot_pass 计算条件，保留为待审证据，不拦截此项工程全量重建。
- CPU-only；不请求 GPU，不计算真假检测分数，不训练/更新权重，不下载批量媒体。不得读取封存终测、187 备用、LIF 确认组，不触碰 A/总控。
- 运行前核验配置 SHA、源码 SHA、prereg SHA、code commit、pilot receipt SHA、冻结资产 SHA、新目录/结果目录状态和资源余量。起动器预检必须全部通过才能建 `results/` 并写 `pre-run.json`。
- B8 根累计体积上限 1 GiB，云端可用空间下限 40 GiB；越线立即停止并保留现场，不扩容。发现本次 verifier 失败后仅以新运行号 full-screen-02 重跑，不覆盖旧目录。
- 进程以固定 PID 轮询至退出，记录真实状态/退出码；运行中持续核验 100 行检查点和最终资源值。成功输出必须包含独立并集复算、候选/阴性样本分母与 SHA、每个 split/route 统计、盲审 manifest/answer-key SHA、日志、提交和只读复算步骤。任何差异或缺失都判失败，不宣称放行。

## 解释边界

完整签名/候选重建通过是工程控制证据，不单独证明真实跨库召回或整库误报率。候选外阴性只反映后级随机阴性；候选内 hard negatives 与所有新实质候选分开复核。输入回放 CPU residual 仍超 B7 `1e-6` 原门槛，权重身份相同不重复选择，full-screen 不改变这两项判断。

配置： [B8_FULL_SCREEN_CONFIG_02.json](B8_FULL_SCREEN_CONFIG_02.json)。
