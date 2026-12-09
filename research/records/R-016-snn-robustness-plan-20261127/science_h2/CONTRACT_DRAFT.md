# H2 contract draft — 2026-11-28

No training has yet started. GPU observed idle (0 MiB). Remote source: /root/autodl-tmp/cvpr27.

Full target: frozen X-CLIP B16, seven input channels, 14x14 patches, T8 at 8fps, temporal width256 depth8 heads4 MLP ratio2.5. Paper temporal module count9.28M; training10 epochs, AdamW lr1e-5 WD.01, effective64, label smoothing.1, auxiliary BCE.2 and contrastive.3. Controlled 2x2 fixes framewise linear attention and all other operators, varying only input integration and multilevel discrete activation. Original ANN is a separate confounded reference.

Inventory (filename-level only, not exhaustive identity audit): DINOv2/B14, DINOv3/L16, RAFT-small, CaDet seed0-2 and Wan2.1 present. No XCLIP-named file or HF hub cache found at maxdepth5. This does not prove absence of renamed weights. Official checkpoint acquisition and exact requirements remain unresolved.

Permitted fallback is a pixel-only full-depth mechanism pilot with five residual channels (or two explicitly zero trajectory channels), not MAST reproduction. Proposed exposed O/V 24-ancestor development split:16train/4calibration/4evaluation, fixed from SHA of actual source_video_id, never null split_group_id. Fit clean inputs only; choose threshold on calibration clean real then freeze across15 degradation conditions. Four calibration reals cannot validate1%FPR. All scores are development evidence, no final/generalization claim.

Before training: independently audit ancestry/labels and model contract, run short profile and record actual epoch/GPU costs, freeze bounded equal budget, and test actual operators. No purchase, deletion, or sealed final data access.
