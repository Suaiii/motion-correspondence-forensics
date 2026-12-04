"""Paired-source descriptive bootstrap, conditional on fitted CV models."""
import argparse, json
from pathlib import Path
import numpy as np
from run import KINDS, auc

ap = argparse.ArgumentParser()
ap.add_argument('output', type=Path)
args = ap.parse_args()
all_rows = {}
fingerprints = set()
for seed in range(3):
    for kind in KINDS:
        fits = [json.loads((args.output / f'fold{fold}' / f'{kind}_seed{seed}.json').read_text()) for fold in range(5)]
        assert all(fit['fold'] == fold and fit['seed'] == seed and fit['kind'] == kind for fold, fit in enumerate(fits))
        assert all(all(r['fold'] == fit['fold'] for r in fit['test']) for fit in fits)
        entries = [r for fit in fits for r in fit['test']]
        keys = [(r['source_group'], r['arm']) for r in entries]
        assert len(entries) == 48 and len(set(keys)) == 48
        paired = {}
        for r in entries:
            assert (r['arm'] == 'V') == bool(r['label'])
            paired.setdefault(r['source_group'], {})[r['arm']] = r
        assert len(paired) == 24 and all(set(p) == {'O', 'V'} for p in paired.values())
        assert all(p['O']['fold'] == p['V']['fold'] for p in paired.values())
        fingerprint = {fit['input_fingerprint'] for fit in fits}
        assert len(fingerprint) == 1
        fingerprints.update(fingerprint)
        all_rows[seed, kind] = (paired, fits)
assert len(fingerprints) == 1
summary = []
for seed in range(3):
    reference, _ = all_rows[seed, 'mean']
    sources = sorted(reference)
    av = np.array([reference[s]['O']['logit'] for s in sources])
    bv = np.array([reference[s]['V']['logit'] for s in sources])
    rng = np.random.default_rng(20261125)
    weights = [np.bincount(rng.integers(24, size=24), minlength=24) for _ in range(2000)]
    base_boot = np.array([auc(av, bv, w) for w in weights])
    for kind in KINDS:
        paired, fits = all_rows[seed, kind]
        assert sorted(paired) == sources
        assert all(paired[s]['O']['fold'] == reference[s]['O']['fold'] for s in sources)
        a = np.array([paired[s]['O']['logit'] for s in sources])
        b = np.array([paired[s]['V']['logit'] for s in sources])
        boot = np.array([auc(a, b, w) for w in weights])
        fold_aucs = []
        for fold in range(5):
            ids = [i for i, s in enumerate(sources) if paired[s]['O']['fold'] == fold]
            fold_aucs.append(dict(fold=fold, sources=len(ids), auroc=auc(a[ids], b[ids])))
        summary.append(dict(seed=seed, kind=kind, oof_auroc=auc(a,b), source_bootstrap95=np.quantile(boot,[.025,.975]).tolist(), delta_vs_mean=auc(a,b)-auc(av,bv), paired_delta95=np.quantile(boot-base_boot,[.025,.975]).tolist(), folds=fold_aucs, mean_fold_auroc=float(np.mean([r['auroc'] for r in fold_aucs])), parameters=fits[0]['parameters'], train_seconds=sum(f['seconds'] for f in fits), spike_rates=[f['spike_rate'] for f in fits]))
out = dict(status='complete_native49_OV_exploration_only', sources=24, input_fingerprint=next(iter(fingerprints)), bootstrap_repeats=2000, bootstrap_seed=20261125, uncertainty='Conditional on fitted CV models; no retraining bootstrap. OOF scores may differ in scale across folds; fold AUCs also reported.', inference_boundary='No independent generator, degradation transfer, SNN novelty, or sparse compute claim.', results=summary)
(args.output / 'SUMMARY.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
