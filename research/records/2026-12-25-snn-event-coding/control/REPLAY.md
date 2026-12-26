# 复核本批结果

以运行号、发布提交和 SHA-256 对齐。不要用工作树当前分支名、会话名称或缓存行号代替它们。协议基点 `d7c1cf6`；[共同合同](../run.json)、[A 参数](../a/config.json)、[B 准入修正](../b/PROTOCOL.md)、[C 评测](../c/PROTOCOL.md)、[稠密模型和遮挡](PROTOCOL.md)。

## 用哪份代码

| 过程 | 实际提交 | 云端相对运行根的证据 |
|---|---|---|
| B 盲态解码、准入、总控独立逐对核对 | `2b9b3ce`、`337ebad` | `data/survey/`、`data/cohort.jsonl`；[准入](admission.json)与[独立核对](independent.json) |
| 原片缓存、转码、三处理缓存 | `3c0bab6`、`6014398`、`6e1defd` | `data/<view>.{pt,ready.json}`、`data/render32/` |
| A 训练和四视图分数 | `2138ca1`，集成对应 `5a03a06` | `train/seed{17,29,43}/{OD,OC,SD,SC,TD,TC,SF,TF}/`，[训练回执](train_a.json)。`training:false` 与 `inference:false` 指签收脚本未再训练或预测，实际更新量见 `endpoints` |
| 稠密 AN 和门图遮挡 | `897e2b1` | `train/seed*/AN/`、`masks/seed*/<arm>/`；主要训练引擎只加 AN 的梯度参数核对 |
| 语义和统计参照一次拟合，独立 C 评测 | `123c7c8`、`1b6bff6` | `eval/refs/refs.npz`；`eval/1b6bff6961d7af4d9763350b8921aff06de179f3/full/`。`first6`、`three` 仅为中途输出 |
| 总控评测和复核 | `70a25ce` 点值、`09482eb` 重抽、`95924bd` 对账与遮挡汇总 | `control/full/`、`control/score/`、`control/compare.json`、`control/masks/` |
| 已有预测的错误分解 | `510fce4` 四视图、`7c51a12` 语义互补、`3094fde` 排序、`dba6aa7` 运动、`f4d38e3` 共同命中 | `control/{exfull,repair,pairs,motionfull,retained}/` |
| 补充核查 | `ea5df2d` 媒体、`099a599` 分数移动、`cdd75f6` 输入、`d6a2773` 训练记录、`461e033` 遮挡分层 | `control/{drift,input_path,mask_groups}/`、`control/health.json` |
| 固定与等误报分开核查 | `92033fa` 逐源排名、`2c38e09` 同片检出交集 | `control/scale_counts.json`、`control/overlap/`。后验查错，既有工作点，无新训练或调参 |
| 全部进程与图表 | `4a67209` 时间核对，`33a0051` 比较图 | `control/wall.json`、`control/figures/full.{json,png}` |

在 A 和总控上分别使用 `code_a/<完整 SHA>/src`、`code_control/<完整 SHA>/src`，代码归档和每个文件逐字节验证。C 直接核验 4 份 Python 和配置。模型文件和逐片分数只在训练机；本目录 JSON 用 `relative_path` 和 `cloud_sha256` 指向云端原件，`summary` 是内容，局部设备标识已去掉。外包装的文件摘要与原件不同。除早期两份脱敏记录外，`check_release.py` 按原格式重建并验证摘要。总控看完 24 组结果后另列探索项 `J=(SD−OD)−(SC−OC)`，沿用同一组重抽；C 的重抽对账针对计划内的主要估计量，不涵盖 J。

## 云端只读重算

在 `runs/snn_event_20261225_v1` 目录下执行。第一段验证训练产物与 C 的输出摘要，第二段独立复核两实现，对比使用已存的原始计数、来源分数和重抽结果。均不提交显卡任务，也不重拟合参照。

```bash
CUDA_VISIBLE_DEVICES='' /root/miniconda3/bin/python -B - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
read = lambda p: json.loads(p.read_bytes())
digest = lambda p: sha256(p.read_bytes()).hexdigest()
data = Path('data')
t = Path('train')
audit = read(t/'a-verified-all.json')
control = read(t/'control-train.json')
assert audit['verified'] and control['verified'] and audit['n_models']==24
assert control['main_commit']==audit['commit']
views = audit['checked']
assert len(views)==4
for view, meta in views.items():
    assert digest(data/(view+'.pt'))==meta['sha256']
ref = Path('eval/1b6bff6961d7af4d9763350b8921aff06de179f3/full')
c = read(ref/'receipt.json')
assert c['verified'] and c['mode']=='full'
assert all(digest(ref/k)==v for k,v in c['output_sha256'].items())
assert digest(ref/'receipt.json')==read(Path('control/compare.json'))['c_receipt_sha256']
files = c['endpoints']['endpoint_files']
models = set()
for k, seal in files.items():
    s, arm, v = k.split('/')
    base = t/('seed'+s)/arm
    assert digest(base/(v+'.ready.json'))==seal['ready'] and digest(base/(v+'.npz'))==seal['npz']
    rec = read(base/(v+'.ready.json'))
    ck = read(base/'trained.json')
    assert rec['checkpoint_sha256']==ck['sha256'] and rec['cache_sha256']==views[v]['sha256']
    assert ck['steps']==1880 and ck['visits']==120000
    if base not in models:
        assert digest(base/ck['file'])==ck['sha256']
        models.add(base)
assert len(files)==108 and len(models)==27
print('verified',len(models),'models',len(files),'predictions')
PY
```

```bash
CUDA_VISIBLE_DEVICES='' /root/miniconda3/bin/python -B - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'code_control/95924bd34d329e718f2172f5c80fe75348e5fd61/src/research-code/snn_mast_baseline/event_control')
from compare import check_direct, concordance, read, EVALUATOR
report = read(Path('eval')/EVALUATOR/'full/results.json')
print(check_direct(read(Path('control/full/cells.json')),report))
print(concordance({k:read(Path('control/score')/(k+'.json')) for k in ('raw','fusion')},report['bootstrap']))
PY
```

## 本地复查与表格重建

在本页所在目录执行。`check_release.py` 核对交叉引用和数值关系；本地摘要无法代替云端二进制核查。`source_counts.py` 只需 C 的逐来源 CSV 原始字节，禁止转换换行符。`working_point.py` 用 Pillow 和中文字体（非 macOS 可设 `CJK_FONT`）。

```bash
python3 -B check_release.py full
python3 -B tables.py full
python3 -B source_counts.py < per_source_metrics.csv
python3 -B working_point.py full
python3 -B explore.py full ../../../../research-runtime/snn_event_20261225_v1/report.html
```

离线对照页由 `explore.py` 生成，只含聚合数据。三个处理均用各自共同原片，CRF32 混合组的原片数为 668。两种缩放共用一份原片子集，C 表未另列这份原片的逐种子整数，另用 [scale_counts.py](../../../../research-code/snn_mast_baseline/event_control/scale_counts.py) 从总控 `control/full/cells.json` 导出并逐项对齐均值。

另核对 C 表和总控报告中各具名来源、Pika 和混合组的等误报召回与 AUROC，均在同一视图内共用真片分数。[逐片对齐](../../../../research-code/snn_mast_baseline/event_control/overlap.py) 中 `held` 按九源等权，先按每源全分母计两种阈值下的检出交集，`real` 是真片被误判为假的比例。对恰好落在分界的同分样本使用同片共享的均匀随机数算期望交集，不实际随机判决。

只保留早期 24 模型的签收摘要和变化判断。中间 `paired_means`、`paired_resources`、`paired_common` 以最终包含 AN 的结果为准；相关文件仍在云端 `control/paired/`。`clean_metrics.csv` 对应较早的 24 组原片核查，最终判断用 27 组全量表。
