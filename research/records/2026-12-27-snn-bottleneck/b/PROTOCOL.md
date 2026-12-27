# B protocol (locked 2026-12-27 UTC)

**2026-12-27 开训前修订：以下为初稿。转码索引检查失败，未产生模型。[实际方案](EXECUTION.md) 取代此处位移操作、运行号与执行顺序。**

## Frozen inputs

- Cloud project: `/root/autodl-tmp/cvpr27`.
- Read-only caches: `runs/snn_event_20261225_v1/data/clean.pt` (SHA-256 `138527c09555203cf9b53f893c313d4cec7b8c4ad6e081db236b214dc4386380`) and `crf32.pt` (SHA-256 `0e075da1e2c1671bed836e842197f5a6cae7918a8d70f019d7dd3df4589397ae`). Cohort manifest SHA-256 `74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f`.
- A cache row is joined to the cohort manifest by `sample_id`; no row is joined by worker completion order. The seven-channel residual is the archived `[8,7,14,14]` float32 tensor. Existing X-CLIP extraction is never recomputed for E0.
- The CRF32 view is joined by `sample_id` to the sealed renderer marker in `data/render32/clips/*.json`. Its eight rendered PTS must equal the clean row's native PTS. The old cache and old run folders are never written.

## Fixed populations

- Train: `split=train`, the first 6,000 K400 rows and first 6,000 Pika rows after sorting by SHA-256(`b:snn-b-train:` + `sample_id`). No calibration or development row may occur in train.
- Calibration: all 1,000 `split=calibration`, label-zero K400 rows.
- Development: all CRF32 rows (2,000 K400 real, 1,000 Pika seen, 668 WildScrape mixed, 6,876 held fake from Crafter, Gen2, HotShot, Lavie, ModelScope, MoonValley, MorphStudio, Show_1 and Sora). Primary macro averages only the nine held sources. Clean scores use the same sample IDs in the same order.
- Low-motion real panel: 200 K400 development rows with the lowest clean `mean_motion`, tie-broken by the same SHA-256 order. The list is frozen before any score is read.

## Encoders

`E0` maps each nonnegative residual value `x` to `a=x/(1+x)`. D carries a per-element quantization remainder: `u=16a+0.5e`, `n=clip(floor(u+0.5),0,16)`, `e=u-n`; F uses `a` directly. The first two padded time/channel positions stay zero.

`E1` uses the same E0 levels, then estimates an integer displacement for each target grid cell and adjacent pair. The estimator uses only a 5×5 average-pooled luma block downsampled to 14×14 and compares the nine candidate source cells in squared error. Candidates outside the grid use edge replication. The chosen displacement is the argmin with lexicographic tie order `(dy,dx)`. The estimated displacement is used only to gather the current high-frequency residual map into the previous-frame coordinate; no residual channel is used to estimate the displacement. E1-Z uses the same gather kernel and all zeros for the displacement map. It is a capacity and boundary control, not a learned baseline.

For every E1 clip and view, record mean absolute displacement, nonzero displacement fraction, candidate cost at the selected shift, zero-shift cost, valid/edge fraction, and whether the frame pair had any effective cell. The raw low-frequency luma and decoded frames are transient and are not archived.

## Readouts and training

- `R0`: relation features from the six nonzero time steps: rate/dispersion, four spatial or temporal same-grid products at raw and spatially standardized scales, and exponentially weighted historical innovation products. Fit a weighted logistic head with the pre-registered rare-motion weights and L2 penalty `0.0005`; no source, view, or development score is used.
- `R1`: `Conv3d(7,24,kernel=3,padding=1) -> GroupNorm(6,24) -> GELU -> depthwise Conv3d(24,24,kernel=3,padding=1) -> GELU -> AdaptiveAvgPool3d((4,7,7)) -> Linear(4704,64) -> GELU -> Linear(64,1)`. The pooled tensor keeps a visible 4×7×7 time-space grid. D and F have identical parameter counts and all optimizer settings.
- R1 uses AdamW, batch 64, 1,880 updates, learning rate `1e-3`, cosine decay to `1e-5`, weight decay `1e-4`, gradient norm cap 5, BCE-with-logits with the same rare-motion weights as R0. For each seed in `{17,29,43}`, one deterministic row-order stream of 120,320 visits is generated and reused by D and F. CUDA and PyTorch deterministic flags are set before model construction. Only the terminal state and its digest are retained.

## Scoring

The strict 5% cutoff is the 51st largest of the 1,000 calibration scores. A clip is positive iff `score > cutoff`. Fixed-cutoff actual FPR is the K400 count divided by 2,000. Equal-FPR recall uses the empirical K400 5% operating point with linear tie interpolation; AUROC uses pooled pairwise ranks within each held source. All scores are float64 on export, with IDs, source, ancestor, view, score, cutoff, and decision.

For paired bootstrap, source groups are K400 plus each held source, sorted by ancestor. Four thousand common resamples are drawn within every group; fixed-cutoff intervals reuse the frozen cutoff, while recalibrated intervals resample the 1,000 calibration scores and reselect the strict rank cutoff. Percentile limits are 2.5/97.5. The same resample indices are used for clean and CRF32 and for every contrast.

## Outputs

`runs/snn_bottleneck_20261227_v1/b/` contains `identity.json`, `material.json`, `scores.npz`, `summary.json`, `bootstrap.json`, terminal models, and `receipt.json`. The receipt records code/protocol/config hashes, cache hashes, row hashes, endpoint count, E1 materialization checks, and all output digests. Large tensors remain on the cloud.
