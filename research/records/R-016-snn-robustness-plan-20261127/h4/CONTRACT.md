# H4 evaluation preparation — 2026-11-28

Software-only synthetic check passed locally: `python3 -m unittest discover -s research-code/snn_robust_h4 -v` (1 test). No H4 scientific experiment or training occurred.

`evaluate.py` calibrates a strict `score > threshold` decision on clean real calibration rows only. Each condition reports real FPR and fake recall separately, with absent classes marked null. Source checks use ancestor IDs (O/V share ancestor), reject overlap with train/calibration and reject any split except development_test. Unseen flags are checked against frozen seen-condition names. Final/sealed data must not enter this interface.

Before scientific execution freeze: target alpha, score direction, calibration sample list/hash, trained checkpoint hashes, all seeds/budgets, common preprocessing, training condition list and distinct held-out severity/codec/scale/multigeneration groups. Add source-cluster bootstrap intervals and mixed treated-real/clean-fake AUROC, cross-real-source FPR, and fairness validation across both classes. Current helper is deliberately partial and cannot authorize formal evaluation.

Matched mechanism matrix: none, real codec augmentation, clean/degraded consistency, homeostatic threshold, energy gate, proposed degradation gate; each paired SNN/ANN with identical input/backbone/budget. Proposed gate must use H3-approved signal; energy gate is a negative/comparator mechanism. Expert scales, parameter/compute matching and gate inputs must be frozen before fitting. Do not tune thresholds per condition or test source.

Blocking: H1 repaired physical-time input evidence; H2 numerical verification and trained matched four-arm baselines; H3 within-condition class leakage and performance-loss prediction evidence; frozen minimum useful gain and clean-performance equivalence margins; adequate independent real calibration/test sources (24 cannot validate 1% FPR). H4 cannot be called successful until these dependencies and independent confirmation are fulfilled.

H2 scaffold limitations: fixed tau/threshold; shared frame-local linear attention is not published MAST spiking attention; terminal EMA shared across arms; no frozen X-CLIP semantic trajectory input. Original `hard_five_levels` assertion checks only four levels. Separate `test_h2_boundaries.py` adds 2.5 and all threshold/saturation boundaries without changing H2 sources.

## Actual verification update

Both `python3 research-code/snn_robust_h4/test_contract.py -v` and unittest discovery now run 2 tests successfully. Earlier direct invocation ran only one because the second class followed `unittest.main`; main was moved to the end. ValueError guards are present in the actual file.

Remote Python `/root/miniconda3/bin/python` has torch 2.8.0+cu128. H3 agent ran original H2 numerical tests: failure at `impulse_memory_True`. This was a faulty positive control: projected amplitude 1 resets to .75, next leaked membrane .375 is below the .5 spike boundary. Under explicit parent authorization, only positive-control pulse amplitude changed 1→3, giving next membrane 1.125. Updated test uploaded; model untouched. Independent 12-point full-five-level/threshold/saturation boundary test passed remotely via H3, with finite gradients. Full-suite rerun remains pending. No scientific claim follows.
