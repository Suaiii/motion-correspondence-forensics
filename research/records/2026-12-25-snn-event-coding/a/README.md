# A 线训练代码交接

本批 A 仅由总控在原服务器启动一次。代码在 `research-code/snn_mast_baseline/event_a/`，执行提交 `2138ca16d9c0af1658504ec868ae65cb9b5a00b2`（本地发布分支 `snn/event-a-release-20261225`），基点 `0bb44d2459bc9b6db28a83bd44dbe1baeee9b612`。见 [预注册](PROTOCOL.md) 与 [配置](config.json)。使用总控 `d7c1cf602fdbada73ecde905683429c63d9ebe1c` 的运行合同。只训练三种子六格及 SF、TF，不涉及 B、C、AN 的作业。

## 生成交接件

在上面指定的执行提交上运行。集成分支保留程序，但提交树不同，不用集成分支 HEAD 重新生成本轮交付。打包用系统 Python 3，测试需已有 PyTorch 和 NumPy。Git bundle 仅包含 A 在上述基点之后的提交。

```bash
p=research-code/snn_mast_baseline/event_a
a=research/records/2026-12-25-snn-event-coding/a
python3 -B "$p/pack.py"
d="$a/delivery/$(git rev-parse HEAD)"
(cd "$d" && shasum -a 256 -c SHA256SUMS)
git bundle verify "$d/event-a.bundle"
py="${EVENT_A_PYTHON:-$PWD/research-runtime/snn_robust_venv/bin/python}"
EVENT_A_LOCAL_CHECK="$PWD/$d" EVENT_A_PYTHON="$py" bash "$d/event-a.sh" check
```

交接脚本内含固定版本 Git 归档、公共 `model.py` 只读副本和配置。脚本安装到 `code_a/<执行提交>/src`，逐字节核对内容，不依赖远端检出分支，也不读取原视频或历史权重。单文件即可交付。`EVENT_A_LOCAL_CHECK` 只允许本机 `check`，拒绝启动。

## 总控云端命令

将交接件 `event-a.sh` 放到以下 `code_a/` 中。只需 Linux 原环境、`/root/miniconda3/bin/python`、PyTorch、NumPy 及 `nvidia-smi`，不安装依赖。`check` 仅 CPU 合成自检。`start` 已内置同一自检，随后分进程执行队列并立即返回队列 PID。`queue_submitted` 仅表示派发成功。用 `status`、控制台和进度文件确认实际开始。缺少 clean 时返回 `started=false` 并退出。

```bash
cd /root/autodl-tmp/cvpr27/runs/snn_event_20261225_v1
bash code_a/event-a.sh check
bash code_a/event-a.sh start
bash code_a/event-a.sh status
tail -n 30 train/a-console.log
```

同一 `start` 命令用于恢复，持续运行时第二次调用会退出。`queue-a.lock` 从父进程传到当前 worker。单个 worker 在 CPU 查完缓存与配对身份后才请求 `runs/r016_training_20261201/gpu.lock`，只使用第一块卡，进程退出即释放。每个阶段独立创建进程。没有后台等待缓存、自动重试或新批次。原片先做 17 六格训练和独立 clean 推理，CPU 通过 `first6` 核验后再推进 29、43，之后三个种子的 SF、TF。各批训练后做 clean，全部训练结束才处理已就绪的 CRF32、scale320、scale480。缺失视图写 pending 并退出。到齐后重用 `start` 可补缺。以下按需单独调用，各行各自独立，勿并发启动。

```bash
bash code_a/event-a.sh start train
bash code_a/event-a.sh start clean
bash code_a/event-a.sh start crf32
bash code_a/event-a.sh start scale320
bash code_a/event-a.sh start scale480
```

`start train` 只训练。单视图命令要求 24 个终点完备，绝不调用训练。若需前台执行，以 `run` 替换 `start`。CPU 只读验收命令如下，按阶段选一条。`first6` 检查 17 六格和 clean。`train` 检查 24 个末轮权重。`present` 需要全部原片，对完全未导出的附加视图列 pending，残缺视图报错。`all` 要求 24 个端点和四视图共 96 份预测与回执完整。也可用 `verify crf32` 等逐视图验收。

```bash
bash code_a/event-a.sh verify first6
bash code_a/event-a.sh verify train
bash code_a/event-a.sh verify present
bash code_a/event-a.sh verify all
```

## 交给 C 的证据

- `train/a-version.json` 保存执行 SHA、归档和合同摘要。`a-<view>.json` 保存 B 的提交、缓存摘要、样本次序摘要及分组数。`a-verified-<scope>.json` 仅在完整核验通过后发布。状态在 `a-status.json`，历史在 `a-queue.jsonl`、`a-console.log`。
- `train/seed{17,29,43}/a-pairing.json` 保存同种子共享初始化和逐轮顺序摘要。`<arm>/identity.json` 增加臂名。`engine.plan` 可直接复用，索引针对按 sample_id 排序后的训练键映射回缓存全局行，逐轮 SHA 用紧凑 UTF-8 JSON 数组加换行。第 1 轮的前 128 条按训练类别配平，具体方法见预注册。
- 每臂的 `progress.json` 和 `events.jsonl` 记录步、尾批、梯度、学习率、速率、显存峰值、剩余空间和锁等待。`pilot.json` 的整批秒数是前 128 条的纯训练外推。`seed17/OD/paired_probe.json` 给出同权重 S/T 分时刻差异。各臂 `initial_diagnostics.json` 与 `terminal_diagnostics.json` 的数组从第 0 步到第 7 步。D 给真实五档计数占比，C/F 用最近档描述并列 `off_grid`。这些证据只作工程检查。
- `latest.json` 指向当前有效 `checkpoint-{0,1}.pt`。第 2 步、每 50 步和每轮末保存。进度可能领先断点，重启后从最后完整步续算。`trained.json` 绑定末轮权重、步数、访问和哈希。不能手工挑选前一槽。权重、优化器和逐片预测留云端。
- `<view>.npz` 只含一维 `sample_id` Unicode、`logit` FP32，`allow_pickle=False`。clean 先校准后开发，其他视图仅实际开发片，各切分按键排序，跨视图务必按 sample_id 配对。NPZ 原子写入并回读后发布 `<view>.ready.json`，字段含 `verified,seed,arm,sha256,cache_sha256,clean_sha256,commit,steps` 及权重、配置和 ID 摘要。无回执不得消费。
- 低于 15 GiB、预算内无法保存所需断点、需扩容、非有限值、缓存或身份冲突立即停报。修复前保留原目录。前台非零返回或后台 `stopped` 时先查控制台和最后日志，不启动第二条队列。任何新执行版本不可覆盖已封签的旧队列。

本机验收使用合成数据和 CPU。服务器 CUDA 实测、正式训练、逐片评测与方法结论需由总控及独立线单独确认。
