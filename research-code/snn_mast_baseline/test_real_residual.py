import unittest

import numpy as np

from real_residual import fit_real, log_energy, predict, measure


class TestResidual(unittest.TestCase):
    def test_fixed_scaling_press_against_explicit_refits(self):
        rng = np.random.default_rng(3)
        z = rng.normal(size=(40, 6))
        p = z @ rng.normal(size=(6, 9)) + rng.normal(size=(40, 9)) * .1
        o = rng.normal(size=40)
        fit = fit_real(z, p, o, dict(floor=1e-6, weight=.5, ridge=.1))
        x = np.c_[np.ones(40), (z - fit['zm']) / fit['zs']]
        y = (p - fit['pm']) / fit['ps']
        errors = []
        for i in range(40):
            ix = np.arange(40) != i
            w = np.linalg.solve(x[ix].T @ x[ix] + np.diag([0] + [4] * 6), x[ix].T @ y[ix])
            errors.append(y[i] - x[i] @ w)
        v = log_energy(np.array(errors))
        np.testing.assert_allclose([v.mean(), v.std()], [fit['rm'], fit['rs']], atol=1e-10)
        a, b = predict(z, p, o, fit), predict(z, p[::-1], o, fit)
        self.assertGreater(b['residual'].mean(), a['residual'].mean())
        np.testing.assert_array_equal(b['original'], a['original'])

    def test_role_swap_strict_threshold_and_ties(self):
        cal = np.arange(400)
        dev = np.repeat([379., 380., 379.], 20)
        pos = np.arange(60).reshape(3, 20)
        np.testing.assert_allclose(measure(cal, dev, pos, 1, 21).mean(1), [0, 1, 0, .05])
        np.testing.assert_allclose(measure(cal, dev, pos, 2, 21).mean(1), [0, 0, 1, 1])


if __name__ == '__main__':
    unittest.main()
