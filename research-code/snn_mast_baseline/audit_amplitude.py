"""Post-hoc audit of a fixed control. No weight, cutoff or feature selection."""
import json
from pathlib import Path
import sys

import numpy as np

from real_residual import require, sha


def moments(batch):
    frames = batch[:, 2:].astype(float)
    mu = frames.mean((3, 4), keepdims=True)
    sd = frames.std((3, 4), keepdims=True)
    normalized = (frames - mu) / sd.clip(min=1e-8)
    stats = np.stack([mu[..., 0, 0], sd[..., 0, 0],
                      np.mean(normalized**3, (3, 4)), np.mean(normalized**4, (3, 4))], axis=2)
    return np.stack([stats.mean(1), stats.std(1)], axis=1).reshape(len(batch), 56)


def equal_fpr(real, fake):
    # Fractionally include the pivot tie group at 5% FPR.
    required = .05 * len(real)
    pivot = sorted(real, reverse=True)[int(required)]
    tie = (required - np.count_nonzero(real > pivot)) / np.count_nonzero(real == pivot)
    return float(((fake > pivot).sum() + tie * (fake == pivot).sum()) / len(fake))


def audit(folder):
    import torch
    torch.set_num_threads(1)
    cfg = json.loads((folder/'input_config.json').read_text())
    prior = json.loads((folder/'config.json').read_text())
    src = Path(prior['source'])
    require(sha(src/'inputs.json') == prior['inputs_sha256'], 'Input manifest')
    manifest = json.loads((src/'inputs.json').read_text())
    require(sha(Path(cfg['cache'])) == cfg['cache_sha256'], 'Cache')
    cache = torch.load(cfg['cache'], weights_only=True, mmap=True, map_location='cpu')
    rows, grid = cache['rows'], cache['residual'].numpy()
    panel = np.asarray(manifest['layouts']['989'])
    cal = np.array(manifest['cal'])
    roles = ['real', 'HunyuanVideo', 'Wan2.1']
    require(all([rows[i]['archive_role'] for i in g] == roles and
                len({rows[i]['ancestor_id'] for i in g}) == 1 for g in panel.T), 'Role join')
    train = [i for i, r in enumerate(rows) if r['split'] == 'train']
    for split, indices, n in [('train', train, 399), ('calibration', cal, 400),
                              ('development_test', panel.ravel(), 989)]:
        require(len({rows[i]['ancestor_id'] for i in indices}) == n and
                all(rows[i]['split'] == split and rows[i]['label'] == int(rows[i]['archive_role'] != 'real')
                    for i in indices), 'Split labels')
    require(all(rows[i]['archive_role'] == 'real' for i in cal), 'Calibration labels')
    features = np.zeros((len(rows), 56))
    idx = np.r_[cal, panel.ravel()]
    for ids in np.array_split(idx, 64):
        features[ids] = moments(grid[ids])
    dev_lookup = {i: j for j, i in enumerate(manifest['dev'])}
    outcome = {}
    result = json.loads((folder/'input_result.json').read_text())
    for d, target in [('H', 2), ('W', 1)]:
        model = result['heads'][d+'_amplitude']
        score = features @ model['coefficients']
        threshold = sorted(score[cal], reverse=True)[20]
        require(abs(threshold - model['cutoff']) < 1e-8, 'Replayed cutoff')
        selected = panel[[0, target]]
        hit = score[selected] > model['cutoff']
        eq = equal_fpr(*score[selected])
        ref = result['metrics'][d]['original']['amplitude']
        np.testing.assert_allclose([*hit.mean(1), eq], [ref['fpr'], ref['held'], ref['equal5']], atol=1e-10)
        original, matched = [], []
        for seed in prior['seeds']:
            cell = src/'models'/f'{seed}-{d}-i1d1-D'
            require(sha(cell/'heldout.npz') == json.loads((cell/'heldout.json').read_text())['data_sha256'],
                    'Baseline seal')
            with np.load(cell/'heldout.npz', allow_pickle=False) as data:
                require(data['dev_indices'].tolist() == manifest['dev'] and
                        data['cal_indices'].tolist() == manifest['cal'], 'Score identity')
                vals = data['O_dev'][[[dev_lookup[i] for i in indices] for indices in selected]]
                original.append(vals > sorted(data['O_cal'], reverse=True)[20])
                matched.append(equal_fpr(*vals))
        base = np.stack(original)
        before = result['metrics'][d]['baseline']
        np.testing.assert_allclose([*base.mean((0,2)), np.mean(matched)],
                                   [before[0], before[2], before[3]], atol=1e-10)
        outcome[d] = dict(equal5_original=float(np.mean(matched)), equal5_amplitude=eq,
                          gained=int((hit[1] & ~base[:, 1]).sum()), lost=int((~hit[1] & base[:, 1]).sum()),
                          added_fp=int((hit[0] & ~base[:, 0]).sum()), removed_fp=int((~hit[0] & base[:, 0]).sum()),
                          trials_per_role=int(base[:, 0].size))
    return outcome


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    require(sha(folder/'input_result.json') == '34ca8efd89bdd44b7d07095614cb0af318f6bb9f9835c8752d8bb03702f011d7',
            'Frozen result')
    print(json.dumps(dict(commit=sys.argv[2], protocol='research/records/2026-12-20-transfer/AUDIT.md',
                          input_config=str(folder/'input_config.json'), outcomes=audit(folder)), indent=2))
