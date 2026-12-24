# R-016 MAST-style baseline

**当前实验请先看 [STATE](../../research/STATE.md) 和 [实现定位](../../research/records/2026-12-24-snn-retention/README.md)。** B4 D 是独立时序路径 `temporal_features → auxiliary_head`。下方 `run.py` 是早期融合基线示例。旧任务的启动器和固定输入按相应运行提交复现。

本地离线验收：激活项目 Python 环境，在仓库根目录分别执行。A 线依赖上层 `model.py`。前两条是合成与软件测试，第三条用紧凑表重建第一阶段数值。

```sh
PYTHONPATH=research-code/snn_mast_baseline:research-code/snn_mast_baseline/mechanism_a python -B -m unittest -q test_ar2 test_ar5_recheck test_ar5_transport test_ar6 test_ar7
PYTHONPATH=research-code/snn_mast_baseline:research-code/snn_mast_baseline/optimization_b python -B -m unittest -q test_b9_loss test_b10 test_b11
python -B research/records/2026-12-04-snn-propagation/phase1/check.py --merged
```

## Historical N3 baseline

Python 3.11+ and the dependencies in `requirements.txt` are required. Run from the project root. The frozen backbone uses the public Microsoft X-CLIP B/16 checkpoint pinned in `features.py`. Pass `--checkpoint` with a local snapshot on hosts without outbound model access. The server snapshot is `cache/xclip-base-patch16-d6184e3`.

```bash
python research-code/snn_mast_baseline/paired_manifest.py \
  runs/prelim_p3_p7_20261125/manifest.jsonl runs/baseline_manifest.jsonl

python research-code/snn_mast_baseline/run.py cache \
  runs/baseline_manifest.jsonl runs/baseline_features.pt \
  --checkpoint cache/xclip-base-patch16-d6184e3 --device cuda

python research-code/snn_mast_baseline/run.py train \
  runs/baseline_features.pt runs/baseline_seed2025 \
  --seed 2025 --arms i0d0 i0d1 i1d0 i1d1 ann_reference --device cuda

python research-code/snn_mast_baseline/evaluate.py runs/baseline_seed2025/*.jsonl
```

For another development dataset, supply JSON Lines containing `sample_id`, verified `ancestor_id`, `path`, `label`, `condition`, and `split`. Supported splits are `train`, `calibration`, and `development_test`. Include the source SHA-256 as `expected_sha256` when available. To report cross-source false positives, provide `real_source` for each real clip using a stable dataset or cohort name. A stable sample identifier must be reused across conditions. Run different seeds into new output directories.

The four matched arms share initialized weights, seven input channels, frozen semantic features, gated temporal head, frame-local linear attention, loss and training order. `i` controls input membrane integration and `d` controls hard versus continuous activation. The terminal EMA is shared. The dense reference adds space-time softmax attention and local mixing to approximate the paper's separate ANN reference. It should be reported outside the factorial comparison.

This paper-guided reimplementation uses explicit implementation choices for underspecified operators and dimensions. The temporal branch and classifier parameter counts differ from the paper. Frozen X-CLIP features are cached before training, so the runner does not apply the original paper's RGB augmentations or reproduce its effective batch 64 schedule. The default learning rate and epochs follow Appendix H. Control runs can set the same compression conditions with `--train-conditions`. Thresholds are selected once from clean calibration reals using the configured quantile. The CLI records their denominators. A four-real calibration set gives only coarse operating points.
