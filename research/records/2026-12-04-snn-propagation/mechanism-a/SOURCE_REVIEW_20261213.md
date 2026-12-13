# A2｜传播来源验收 · 2026-12-13

**结项：真实合格 0 对。** 已有材料与[过夜来源核验](../OVERNIGHT_SOURCE_REVIEW_20261213.md)没有新增任务日志、提交媒体或首出绑定。现有 Hunyuan 阴性只证明那条候选不合格：有公开提示与 T2V 归档成员，缺母片提交哈希、生成任务记录和首出回执；两侧原生几何为 1920×1080 与 960×544，也缺可比编码历史及同运动层证据。本轮不重复盘点素材，也不把共同文件名、共同提示或事后缩放当成可配对证据。A2 不阻塞 A1。

[采集模板](SOURCE_TEMPLATE.json)接收一条明确候选。把清单与证据文件放在同一个受控目录，所有文件路径相对该目录。在验收前冻结祖先 ID、两侧窗口起点和文件哈希。下列记录应由实际采集／生成日志导出，而不是事后推定：

| 项 | 需要提交的证据 |
|---|---|
| `source`、`first_export` | 指向实际提交给生成任务的原生视频和未经二次转码的第一份输出；保存各自 SHA-256 及有理数窗口起点 `window_start_seconds`。 |
| `task_record` | `mode`、`task_id`、`model_version`、`seed`、`prompt_sha256`、`submitted_video_sha256`、`first_export_sha256`、`submitted_at`、`first_export_at`、`export_ordinal: 1`、`reencoded: false`。保留任务原始回执；`video_conditioned_generation` 和 `video_conditioned_redraw` 分开使用。 |
| `isolation` | 用同一祖先标准从既有划分生成 `train`、`calibration`、`test`、`reserved`、`previously_exposed`、`approved_development` 列表。提供账本本身的哈希，不只声明「无重叠」。 |
| `encoding_motion_record` | 保存两侧 `media` 项的原始 `media_sha256`、`native_window`、`encoding_history`、`motion_stratum`，以及可核验的 `encoder_history_match_basis`、`motion_measurement_method`、`motion_stratum`、`comparable_encoding_history`。编码历史和运动测量须保留原始证据，哈希只能证明验收器读取了指定文件。 |

[验收器](../../../../research-code/snn_mast_baseline/mechanism_a/source_admit.py)只读复算文件哈希、检查隔离和任务绑定，并用 FFprobe 比较原生帧率、至少一秒物理窗口、原生节律与目标时刻的有理 PTS 括号、分辨率／SAR／像素格式／轮转和编码元数据。输入须有完整提交链；模板输出的 `opens_propagation` 恒为 `false`，通过只说明这对材料可继续准备独立开发协议，既有 E2 三方共同剂量门槛不变。

从仓库根目录运行：

```sh
python3 research-code/snn_mast_baseline/mechanism_a/source_admit.py /path/to/candidate/manifest.json research/records/2026-12-04-snn-propagation/mechanism-a/CONFIG_20261213.json
```

[验证回执](SOURCE_ADMISSION_20261213.json)：实际 FFprobe 读取构造视频，完整链通过构造例；祖先泄漏、PTS 窗口错位、不足一秒物理窗口、仅提示、后续转码、字节哈希偏离均被拒绝。历史 Hunyuan 阴性回执的任务输入、任务和首出均为空；工具也拒绝对应的缺证输入。未读额外真实视频、未生成真实候选、未启动传播或 CRF 38。最小下一步是一条可控的视频条件生成任务，自采集起保存母片、实际任务、首出及原生窗口证据，再用同模板盲验一次。
