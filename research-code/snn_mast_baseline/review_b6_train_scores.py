"""Read only existing B6 training outputs to assess score saturation before A-R4."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path('/root/autodl-tmp/cvpr27/runs/snn_ab_20261213_v1/opt_b/b6_frozen_transfer_probe_v1')
ANALYSIS_SHA = 'e2971440f1216fbcc3e17960e47296ac254cae41bf6e018265912f9500ec958f'


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert sha(ROOT / 'analysis.json') == ANALYSIS_SHA
    source_sha = json.loads((ROOT / 'analysis.json').read_text())['input_sha256']
    assert sha(ROOT / 'inputs.json') == source_sha
    data = json.loads((ROOT / 'inputs.json').read_text())
    groups = {}
    for name, item in data['models'].items():
        seed, source, arm, recipe = name.split('-')
        assert recipe == 'D' and source in ('H', 'W') and arm in ('i1d1', 'i1d0')
        directory = ROOT / 'models' / name
        seal = json.loads((directory / 'train.json').read_text())
        assert seal['cell'] == name and seal['input_sha256'] == source_sha
        assert seal['data_sha256'] == sha(directory / 'train.npz')
        with np.load(directory / 'train.npz', allow_pickle=False) as values:
            assert values['indices'].tolist() == item['train']
            z = values['O'].astype(float).reshape(-1)
        y = np.array(item['labels'], dtype=int)
        assert z.shape == y.shape == (798,) and np.isfinite(z).all() and np.bincount(y).tolist() == [399, 399]
        signed = z * (2*y-1)
        residual = 1 / (1 + np.exp(signed))
        stats = dict(error_count_at_zero=int(((z>0) != y).sum()), median_signed_logit=float(np.median(signed)),
                     fraction_signed_above_4_595=float((signed > np.log(99)).mean()),
                     average_wrong_class_probability=float(residual.mean()),
                     mean_BCE=float(np.logaddexp(0, -signed).mean()))
        groups.setdefault(arm + '/' + source, {})[seed] = stats
    assert len(groups) == 4 and all(len(v) == 14 for v in groups.values())
    out = {}
    for group, byseed in sorted(groups.items()):
        out[group] = {}
        for key in next(iter(byseed.values())):
            v = [r[key] for r in byseed.values()]
            out[group][key] = dict(min=min(v), median=float(np.median(v)), max=max(v), mean=float(np.mean(v)))
    print(json.dumps(dict(description='B6 frozen O training logits only. Zero logit is a fit diagnostic, not the calibrated detector.',
                          analysis_sha256=ANALYSIS_SHA, input_sha256=source_sha, models=len(data['models']),
                          rows_per_model=798, groups=out), indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
