"""Read-only post hoc decomposition of the frozen v3 RGB flip contrast."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def audit(path):
    data_bytes = path.read_bytes()
    digest = hashlib.sha256(data_bytes).hexdigest()
    if digest != '43361b07d83d26248d83ebf1714066cf6f82956c2f4f9e860bd9fdcc2d35b03b':
        raise ValueError('Expected frozen v3 holdout detail')
    d = json.loads(data_bytes)
    rows = d['rows']
    groups = [rows[i:i + 3] for i in range(0, len(rows), 3)]
    assert len(groups) == len({g[0]['ancestor_id'] for g in groups}) == 100
    assert all(len({v['ancestor_id'] for v in g}) == 1 for g in groups)
    assert len({v['sample_id'] for v in rows}) == 300
    truth = np.array([v['label'] for v in rows], dtype=bool)
    assert np.array_equal(truth, np.tile([0, 1, 1], 100))
    assert d['zero_phase']['passed'] and d['delivery']['checks_pass']
    # Same ancestor draws for all fixed seeds, both heads and all outcomes.
    rng = np.random.default_rng(29182)
    draws = rng.multinomial(100, np.full(100, 0.01), 4000)
    weights = np.vstack([np.ones(100), draws])
    cols = ['any_flip', 'correct_to_wrong', 'wrong_to_correct', 'net_error_change']
    seeds = ['17', '29', '43']
    report = dict(detail_sha256=digest, condition='phase_0.125', seeds=seeds,
                  ancestor_count=100, clips=300, requests_per_arm=900,
                  bootstrap_seed=29182, bootstrap_draws=4000, points={})
    for alpha in ('0.05', '0.01'):
        point = report['points'][alpha] = {}
        contrasts = {}
        for arm in ('i1d1', 'i1d0'):
            result = point[arm] = {'per_seed': {}}
            blocks = []
            for seed in seeds:
                ref, x = d['archive'][seed][arm], d['scores'][seed][arm]
                assert np.array_equal(x['zero'], ref['clean_archive'])
                cut = ref['cuts'][alpha]
                clean = np.array(x['zero']) > cut
                test = np.array(x['phase_0.125']) > cut
                flip = clean != test
                harm = flip & (clean == truth)
                repair = flip & (clean != truth)
                change = (test != truth).astype(int) - (clean != truth).astype(int)
                block = np.stack([flip, harm, repair, change]).astype(int)
                assert np.array_equal(block[0], block[1] + block[2])
                assert np.array_equal(block[3], block[1] - block[2])
                result['per_seed'][seed] = dict(zip(cols, block.sum(1).tolist()))
                blocks.append(block)
            values = np.stack(blocks)
            result['counts'] = dict(zip(cols, values.sum((0, 2)).tolist()))
            result['distinct_clips_flipped'] = int(values[:, 0].any(0).sum())
            result['flipped_in_multiple_seeds'] = int((values[:, 0].sum(0) >= 2).sum())
            # Three roles per ancestor, three fixed seeds; each draw sums to 100.
            per_group = values.reshape(3, 4, 100, 3).mean((0, 3))
            contrasts[arm] = weights @ per_group.T
        diffs = contrasts['i1d1'] - contrasts['i1d0']
        point['snn_minus_continuous_pp'] = {
            name: dict(estimate=float(diffs[0, k]),
                       paired_95=np.quantile(diffs[1:, k], [.025, .975]).tolist())
            for k, name in enumerate(cols)}
    return report


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
