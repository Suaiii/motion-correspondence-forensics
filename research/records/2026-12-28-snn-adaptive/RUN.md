# 13 路时序专家｜执行记录

协议 `4de78e1`，[PLAN](PLAN.md) 和 [config](config.json) 的状态字段保留开跑前原貌。服务器 `/root/autodl-tmp/cvpr27/runs/snn_adaptive_20261228_v1`。仅本批自有目录写入。输入、断点、逐片预测均留云端，启动端断开后可独立完成。未扩容。

| 阶段 | 提交 / 入口 | 云端证据 |
|---|---|---|
| 重建及检查 | `2da0c8a` · [输入](../../../research-code/snn_mast_baseline/adaptive/build_inputs.py) · [合成检查](../../../research-code/snn_mast_baseline/adaptive/checks.py) | `data/receipt.json`、`synthetic.json`、`preflight.json` |
| 训练及末轮推理 | `2da0c8a` · [入口](../../../research-code/snn_mast_baseline/adaptive/queue13.py) · [模型](../../../research-code/snn_mast_baseline/adaptive/expert.py) · [训练](../../../research-code/snn_mast_baseline/adaptive/training.py) | `status.json`、`progress.json`、`capacity.json`、`endpoints.json`、`train/seed{17,29,43}/{S13,C13,S13K,C13K}/`、`complete.json` |
| 完成后一次评测 | `4bd325a` · [依赖检查](../../../research-code/snn_mast_baseline/adaptive/finish.py) · [主评测](../../../research-code/snn_mast_baseline/adaptive/evaluate.py) · [复算](../../../research-code/snn_mast_baseline/adaptive/recheck.py) | `eval1.status.json`、`eval1/{receipt.json,training.json,scores.csv,result.json,recheck.json}` |

训练与评测分别从 `code/<完整提交>/code.tar` 解包至同目录下 `src`，校验包注释、文件集合和每个字节。使用项目 `environment/venv/bin/python -B -u`，`CUBLAS_WORKSPACE_CONFIG=:4096:8`，OMP、MKL、OpenBLAS 各 2 线程。启动 `queue13.py` 一次；`finish.py eval1` 等训练进程释放锁并写完完成凭据后读取末轮。训练日志 `run-2da0c8ad6.log`，评测日志 `cpu-4bd325a41.log`。首次评测等待器 `0acd26e` 因服务器 Python 缺少 `os.pidfd_open` 在读分前退出，改为等待相同进程持有的文件锁，训练和统计协议未改。

原片 23,557、CRF32 10,544 条。逐片校验原生时间戳、视图、身份、来源及标签。两视图三种子 M 的 MSE 和 D/F 两份 348 维统计最大回放偏差均为 0。`data/receipt.json` SHA256 `480f0ae0229797a74aa718ef4063849a0877cb5ac6f65dc52907163331828707`。

同批 64 条反复 64 步，前后各 8 步平均 BCE：S13 0.71944→0.70129，C13 0.71599→0.69492。丢弃预检状态。正式第 11–50 步 S13 / C13 吞吐 142.79 / 150.87 条每秒，数据等待 0.160 / 0.158 秒，两者分配显存峰值均 1.82 GiB，单断点各 57,956,379 字节。两次第 51 步试算的分数、损失、梯度范数和模型摘要逐项一致。按首对估计跑完剩余 36.1 GiB；这些检查只证明实现可以训练。
