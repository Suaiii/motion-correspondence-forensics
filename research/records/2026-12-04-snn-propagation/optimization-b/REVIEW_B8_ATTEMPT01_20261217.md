# B8 attempt-01 失败现场 · 2026-12-17

## 结果

attempt-01 在候选生成前因本线代码字段错误停止，**没有产生筛查判定或输入回放结果**。不把本次故障算作通过/未通过内容质量门，也不改变 B7 的旧判定。保留现场，attempt-02 沿用相同预注册，修正实现后在新子目录运行。

## 进程与已完成工作

- 云端代码提交：`f8fc71e60ba032d5299b724ffdbec2fa73974053`；运行号 `b8_screen_replay_v1/attempt-01`。
- 内容审计抽中 N3 query 24 条、当前干扰项 96 条；构造了 24 个临时视图并完成 96 条干扰项签名解码。
- 内容脚本在建立候选输入前，因为查询记录用字段 `multitime_hashes`、筛查器误读为 `multitime_signature` 而退出。候选 top-50、独立并集核验、真值映射、阴性抽样和人工复核页均未生成。
- 固定输入回放在 B4 PTS identity join 时，因为 `window_start_pts` 属于 qualification/prepared 记录、不在 cache row 而退出。调用通过核准公共 `gpu-exec`，获得锁后在加载 X-CLIP 前退出；没有 CUDA 特征计算。进程结束后 helper 锁随文件描述符关闭而释放。
- 留存 24 个构造视频及原 `support/`、`pre-run.json`。失败运行现场未清理或覆盖。

## 资源

attempt-01 执行后，B8 根目录仍低于 1 GiB，云端空闲 `75,297,792,000` 字节（约 70.1 GiB），高于 40 GiB 停止线。无扩容、无 detector score、无训练和权重更新。

## 修复及再运行身份

修复分别按冻结记录结构读取 `multitime_hashes`，以及把 B4 `window_start_pts` 与对应 `prepared.json` 记录核验。新运行号为 `b8_screen_replay_v1/attempt-02`，写入独立子目录；attempt-01 原始产物保留。attempt-02 使用提交 `20a917113cdf74128b460f87e0928772606d1a78` 及之后包含筛查字段修复的提交，精确 SHA 写入运行回执。
