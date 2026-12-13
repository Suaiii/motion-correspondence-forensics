"""Numerical and small exact reference checks for the registered protocol."""

import hashlib
from pathlib import Path
import sys

from readout import cutoff, design, fit, objective, offsets, predict, read_json, with_bias
from analyze import auc_draws, resampled_cutoff
import numpy as np


def main(cfg):
    rng = np.random.default_rng(23723)
    matrix = rng.normal(size=(140, 5))
    label = rng.random(len(matrix)) < (0.5 + 0.3 * np.tanh(matrix[:, 1]))
    design_bias = with_bias(matrix)
    params = rng.normal(size=6)
    penalty = np.r_[0., np.full(5, cfg['l2'])]
    _, gradient, curvature = objective(design_bias, label, params, penalty, hessian=True)
    epsilon = 1e-5
    directions = epsilon * np.eye(len(params))
    plus = [objective(design_bias, label, params + direction, penalty, hessian=True) for direction in directions]
    minus = [objective(design_bias, label, params - direction, penalty, hessian=True) for direction in directions]
    assert np.allclose([(above[0] - below[0]) / (2 * epsilon) for above, below in zip(plus, minus)], gradient, atol=1e-10)
    assert np.allclose([(above[1] - below[1]) / (2 * epsilon) for above, below in zip(plus, minus)], curvature, atol=1e-10)
    constant = np.c_[matrix, np.full(len(matrix), np.pi)]
    model, health = fit(constant, label, cfg)
    plain, _ = fit(matrix, label, cfg)
    assert health['dropped'] == 1 and health['gradient_inf'] <= cfg['gradient_tolerance']
    assert np.allclose(predict(model, constant), predict(plain, matrix), rtol=1e-12, atol=1e-12)

    cal = np.array([3., 5., 2., 1., 5., 4., 0., 1.])
    weight = np.array([[1] * 8, [0, 1, 2, 1, 3, 0, 0, 1], [2, 0, 0, 3, 0, 1, 2, 0]])
    rebuilt = resampled_cutoff(cal, weight, 0.25)
    assert np.array_equal(rebuilt, [cutoff(np.repeat(cal, row), 0.25) for row in weight])
    assert np.all(np.sum(weight * (cal > rebuilt[:, None]), axis=1) <= 2)
    fake = np.array([3., 6., 7., 3., 2., 5., 0., -1.])
    expected = []
    for row in weight:
        comparisons = np.repeat(fake, row)[:, None] - np.repeat(cal, row)
        expected.append(np.mean((comparisons > 0) + 0.5 * (comparisons == 0)))
    assert np.array_equal(auc_draws(cal, fake, weight), expected)

    features = {'G': np.zeros((2, 8, 3)), 'quadrants': np.ones((2, 8, 4)), 'control': np.full((2, 8, 4), 2)}
    assert design(features, 'G').shape == (2, 24)
    assert np.array_equal(design(features, 'S')[0], np.tile([0., 0., 0., 1., 1., 1., 1.], 8))
    assert np.array_equal(design(features, 'C')[0], np.tile([0., 0., 0., 2., 2., 2., 2.], 8))
    cfg_tiny = {**cfg, 'rows': {'train': 3, 'calibration': 1, 'development_test': 3},
                'ancestors': {'train': 1, 'calibration': 1, 'development_test': 1}}
    rows = [dict(sample_id=f'{split}-{role}', split=split, ancestor_id=split, archive_role=role, label=role != 'real',
                 expected_sha256=hashlib.sha256(f'{split}-{role}'.encode()).hexdigest())
            for split in cfg_tiny['rows'] for role in (cfg['roles'][:1] if split == 'calibration' else cfg['roles'])]
    assert np.array_equal(offsets(rows, cfg_tiny)[2], [False, True, True])
    rows[3]['ancestor_id'] = 'train'
    try:
        offsets(rows, cfg_tiny)
    except ValueError as error:
        assert 'ancestor isolation' in str(error)
    else:
        raise AssertionError('Overlapping ancestors were accepted')
    rows[3]['ancestor_id'] = 'calibration'
    rows[4]['expected_sha256'] = rows[0]['expected_sha256']
    try:
        offsets(rows, cfg_tiny)
    except ValueError as error:
        assert 'shared across train and development_test' in str(error)
    else:
        raise AssertionError('Overlapping media content was accepted')
    print('PASS: FP64 derivatives, Newton convergence, constants, ties, weighted AUC, feature order, ancestor and media isolation')


if __name__ == '__main__':
    main(read_json(Path(sys.argv[1])))
