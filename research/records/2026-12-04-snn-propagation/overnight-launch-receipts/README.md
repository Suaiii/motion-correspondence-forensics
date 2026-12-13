# R-016 夜间实际执行命令回执 · 2026-12-13

以下两个脚本是从运行中的主实例只读取回的原件。命令和相对路径以 `/root/autodl-tmp/cvpr27` 为基准；其中 `incoming/` 是各自固定的代码快照。记录脚本供核对和复用，旧目录继续由既有进程维护。

| 实际云端命令入口 | 仓库副本 | 云端与仓库副本一致的 SHA-256 |
|---|---|---|
| `runs/r016_overnight_20261213_v1/launch.sh` | [训练命令](training-launch.sh) | `af6eccd583f68a12a9661e3450adedb48747112021d9a59fb227c86e8a62e42c` |
| `runs/r016_overnight_assay_20261213_v1/start.sh` | [独立评测命令](assay-start.sh) | `9b959a99d46ab7c3551111b8badc505b1b2d2f4028d7e9f2cf53abd1a2b3d0e8` |

训练先预检，再进入支持断点恢复的 `queue`。进程终止时原子写出 `launcher.exit`。独立评测在其运行目录中按下面的实际监督命令执行；每阶段保留独立日志与退出码，前一阶段失败不跳过后一阶段。

```bash
for stage in features lif clean micro; do
  ./start.sh "$stage" > "$stage.log" 2>&1
  rc=$?
  printf "%s %s %s\n" "$stage" "$(date -Is)" "$rc" >> stage-status.log
done
```

两个脚本都通过 `bash -n`。每项科学准入还需核对 [执行记录](../OVERNIGHT_EXECUTION_20261213.md) 中对应的产物回执。

[独立核验命令](independent-audit.sh)使用仓库 `ee026712d6b100e09413b2f67cd36424cc953c97` 的核验器。脚本在云端评测目录为 `independent-audit-ee02671.sh`，两端 SHA-256 均为 `f45921334ebc9416b52ce47e29d283536972b184a97eacb20d24eb8a2f452133`。`train` 先查队列成功退出，再独立重算训练封签及全量干净集指标；`seed_replication` 复算独立队列的特征准入；`old_pilot`、`old_holdout` 分别复算特征和 LIF 控制。`lif_confirmation` 仅在旧 100 组达标且预留组完成后使用。输出位于评测目录的 `independent_audit_ee02671/`。

最终导出在云端 `runs/r016_overnight_assay_20261213_v1/exports_reviewed_5af2618/`。以该项目为当前目录，令 `a=runs/r016_overnight_assay_20261213_v1`、`x=incoming/r016_overnight_exports_20261213-5af2618`、`o=$a/exports_reviewed_5af2618`；执行 `/root/miniconda3/bin/python "$x/export_r016_overnight_tables.py" "$a" "$o"`，再用同一解释器执行 `"$x/plot_r016_overnight.py" "$a/clean-summary.json" "$a/micro-summary.json" "$o/learning-and-microdose.png"`（`PYTHONPATH` 指向 `17ad289` 分析快照的 `research-code/snn_mast_baseline`）。导出脚本拒绝覆盖输出目录。仓库副本与[云端 SHA-256 清单](../overnight-final-exports/cloud-sha256.txt)一致。
