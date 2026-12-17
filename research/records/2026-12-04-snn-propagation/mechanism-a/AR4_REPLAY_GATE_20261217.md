# A-R4 strict O replay stop · 2026-12-17

## Observation

After the seed-101 pilot passed, the full queue reused its four sealed cells and began `103-H-i1d1-D`. Under the shared GPU lock, the extractor loaded the frozen B4 D checkpoint and scored the admitted calibration/development rows, but found an original-logit maximum absolute difference of `0.0001723766326904297`, above the preregistered `1e-5` limit. It stopped before threshold flip checks and before publishing a cell artifact or receipt. No other seed-103 endpoint was launched.

The B4 checkpoint, score archive, dense cache, panel indices and full admission have already passed their SHA and identity checks. This numerical mismatch invalidates the endpoint replay gate; it is not a detector result, and it cannot be repaired by loosening tolerance or accepting unchanged threshold decisions.

Queue code `5deed4fe0b9b2e69aeb68f68cbd5db7b757f7f8f`; cloud extractor log SHA-256 `edc70a42272fc8927f43f7c203ed59a05be9f236bc507c9eb15db0b2b55a3e8b`; queue failure receipt SHA-256 `fca143b29550a0bba24a621ca39e039d3bc2e84e88e22939092be660e84a20de`. The shared lock was released. No `103-H-i1d1-D.npz` or receipt exists.

## One read-only engineering check

To locate whether the mismatch comes from collecting gates with `diagnostics=True` or from the frozen model/runtime replay itself, run one locked, inference-only comparison on this same endpoint and rows. In the same process and batch order, compare the archived O scores to (a) the current diagnostic forward and (b) an otherwise identical non-diagnostic forward. Report only per-split maximum differences and threshold flips; save no logits, gate maps, model parameters or raw predictions.

The first debugger invocation acquired the shared lock but stopped at its own code-identity guard because it compared the debugger SHA with the queue SHA. It exited before checkpoint loading or feature reading; no debug result file was written. The guard now verifies the debugger against its own hash manifest. This is an aborted launch, not a second replay measurement.

No further model endpoint is allowed unless this exact replay reaches `<=1e-5` and preserves the zero-flip gate. If the non-diagnostic path matches but the diagnostic path does not, replace gate collection with a non-mutating output hook and then repeat the original O gate for this endpoint. If both paths remain outside tolerance, stop the experiment and report that the sealed B4 endpoint cannot be replayed under the frozen runtime. The remaining 51 endpoints, coefficient fitting, primary analysis and attribution stay blocked.
