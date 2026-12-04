# P3/P7 current execution

Current2026-11-25: P3 completed5400/5400 finite predictions, all1800 inputs; P7 whole/window each1800 complete. P2 generated72/72;24/24sources cross-strength matchedV decodedRGB identical, all finite/steps/FFV1 checks pass. All144baseDINO feature files and180/180 readout fits complete, source-bootstrap summary saved P2_READOUT_SUMMARY.json. Independent readout audit pending. Pixel frame-difference and Hunyuan paired-denoising remain unrun; feature_diff is explicitly feature differences, not pixel differences. No training of final detector or final-set use.

P2 complete-input pooledOOF AUROC seeds0/1/2: strength.3 .549/.550/.554; .5 .587/.602/.613; .7 .656/.682/.688. Single-frame and shuffled controls are comparable at.7; this pilot does not establish temporal-order advantage. Conditional source-bootstrap/perfold results retained; do not infer absence of denoising evidence or broad SNN failure.

Hunyuan full AUROC across3 seeds: original .9618/.9288/.9132; x264 CRF38default .9878/.9861/.9844; x26528 .9410/.9288/.9149. This24-source development pilot does not establish x264 failure; Hunyuan is the only unseen generator. Wan same-VAE and pairedO/V are separate tables. No1%FPR calibration. Actual15conditions comprise original,8x264,1x265,2fps dup/drop,3scales; fixed-B x265, motion interpolation, repeat conversion, crop offsets and multigeneration remain unrun.

P7 limitation:210/360 baseline-gap CIs cross0; ratio has no CI and cannot establish direction. Paired temporal-Hz analyses retain only7source because17FFV1 PTS quantization patterns fail current regularity threshold. Original results retained; no threshold relaxation mixed in.

Historical snapshots below (counts superseded by current paragraph).

2026-11-25. Official fixed-commit CaDet deployed offline; CPU tests11/11 pass. Isolated venv adds av19.0.2, peft0.22.0 and sklearn1.9.1, torch remains2.8.0+cu128. Sanity3 arms×original/CRF28×3 seeds=18 finite predictions, all branch/head values saved. Six P7 inputs succeed after fixing numpy bool JSON serialization; original error log preserved. These single-source values establish execution only, not discrimination or robustness.

Remote run `/root/autodl-tmp/cvpr27/runs/prelim_p3_p7_20261125`. prepare.py full batch PID31540, official-ordered24 unique sources/arm, resume receipts. Full original videos are processed, not silently shortened. All derivatives retain frame-level PTS/type audit. CaDet inputs preserve official native sampling and JPEG95. Same source versions are paired, not counted as independent. Fixed input/operation/P7 contract is P3_P7_CONTRACT.md.

Completed sanity predictions, selection and P7 raw values are local compact snapshots. Batch propagation, batch prediction/bootstrap and P1 O/V reuse remain pending; fps/scale conditions queued, not negative. Baseline/CRF full results will precede broader extension. No1%FPR calibration; no final-set use, training or STATE changes. Shared GPU flock is observed; P1 has priority after short completed B sanity.

Selection is receipt-first24 development exposure, not frozen evaluation split; it must never be relabeled evaluation. Hunyuan is the only unseen generator; Wan is same-VAE and excluded from unseen macro. Summary retains same-source processed/original intersection and reports branch AUROC and paired delta.

## First complete baseline

All24 independent sources/arm scored by all3 public seeds (216 baseline predictions). Hunyuan full AUROC .9618/.9288/.9132, source-bootstrap95% [.908,.997]/[.842,.988]/[.835,.972]. Same-VAE Wan .9531/.9375/.9219, excluded from unseen macro. Artifact/semantic separate scores retained in SUMMARY.json. This is pipeline pilot with one unseen generator, not final generalization. Processing predictions/paired delta await GPU next slot; CPU CRF and symmetric P1 O/V prep continue. GPU baseline released to A480 untiled diagnostic.

## Core CRF snapshot

Public Real/Hunyuan/Wan all24 sources×3seeds×original/CRF23default/bf0/CRF28default/bf0 complete. Hunyuan full AUROC does not drop under these light/moderate symmetric conditions; these are not verified failure points. Paired Vript O/V is a separate distribution and comparison: native centered49,720cap,Wan tiled mode,FFV1, then official CaDet first31/JPEG95. Its original full AUROC about.56–.58 and artifact about.58–.60 do not contradict public fake performance or show VAE evidence absent. Source, content, VAE tiling, delivery and training histories differ. Original raw predictions and source-bootstrap intervals retained; no cross-condition winner selection.

O/V CRF28bf0 was only4/24 at scoring snapshot; next GPU batch will complete it. Do not interpret its partial summary as full24. P2 prep numeric audit proves P1 bf16-first normalization differs from official P fp32-first normalization (54,562,126 scalar differences, maxabs.0038757324); P2 must use separately matched V with identical normalization, latent affine round trip, decoder postprocess, quantization and FFV1. P1 is preserved.

Core five conditions now complete24 sources in each public and paired arm, all3 seeds. P7 common-time[0,4/3s]1800 inputs complete, source-bootstrap raw gaps and real drift in P7_WINDOW_SUMMARY.json. Whole-video remains descriptive due length confounding. Ratio is exploratory, denominator threshold1e-8, raw gap/drift+CI retained; near-zero or uncertain gap cannot support directional mechanism claims or MAST failure.

## P2 single-source engineering status

A001 strength.3 attempt4 passed15 steps, finite,222.78s,5.98GB allocated. Exact posterior mode tensor from P encoding feeds a no-noise/no-transformer matchedV with same affine transforms, decoder postprocess, uint8 rounding and FFV1; lossless RGB roundtrip confirmed. Earlier independent re-encode mismatch and receipt stride error attempts retained. Not outcome selection. P1V is a different numeric preprocessing branch and is not substituted for matchedP2V. .5/.7 must pass before24×3 release; Hunyuan paired denoising unavailable.

P7 whole-video1800 and common4/3s1800 complete; whole-video descriptive only. P3 all1800 CPU inputs complete, core5conditions3seed complete; remainder scores in progress.
