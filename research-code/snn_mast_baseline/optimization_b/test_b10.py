"""CPU-only synthetic regression tests. No archive or network access."""

from itertools import product
import json
import unittest

import numpy as np

from b10_export import reports
from b10_inputs import group_roles, unique_keys
from b10_selection import describe, expand, overlaps, ranked, repeated_top
from b10_stats import (ARMS, METHODS, SEEDS, SOURCES, align, endpoint, gates, panel_results,
                       summarize, transitions, weights)
from b10_verify import Checks, check_contrasts, direct_samples


class RowsAndCounts(unittest.TestCase):
    def test_join_and_corruption(self):
        np.testing.assert_equal(align([11, 31, 7], [1, 2, 3], [[7], [31]]), [[3], [2]])
        for ids, logits, target in [([2, 2], [1, 2], [2]), ([4, 2], [1, 2], [3]),
                                    ([1, 2], [1, 2], [3]), ([1, 3], [1, 2], [3, 3]),
                                    ([-1, 2], [1, 2], [2]), ([1, 4], [np.inf, 0], [4])]:
            with self.assertRaises(ValueError):
                align(ids, logits, target)

    def test_role_and_ancestor(self):
        rows = {10:dict(split='train', ancestor_id='x', label=1, archive_role='H'),
                20:dict(split='train', ancestor_id='x', label=0, archive_role='real')}
        args = (rows, [10,20], 'train', ['real','H'], 1)
        np.testing.assert_equal(group_roles(*args), [[20], [10]])
        for field, value in [('label', 0), ('split', 'dev'), ('ancestor_id','other'), ('archive_role','W')]:
            previous = rows[10][field]
            rows[10][field] = value
            with self.assertRaises(ValueError):
                group_roles(*args)
            rows[10][field] = previous

    def test_selection_rejections(self):
        exposures = {41:2, 18:1, 19:1}
        np.testing.assert_equal(expand({'41':2, '19':1}, exposures, 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            json.loads('{"41":1,"41":2}', object_pairs_hook=unique_keys)
        for counts in [{'42':3}, {'041':2,'19':1}, {'41':3}, {'19':-1}, {'18':1},
                       {'41':2,'19':True}, {'41':2,'19':1.0}]:
            with self.assertRaises(ValueError):
                expand(counts, exposures, 3)

    def test_zero_ties_and_exposure(self):
        ids = np.array([41, 19, 18, 90, 100])
        counts = np.array([2, 2, 0, 0, 0])
        np.testing.assert_equal(ranked(ids, counts), [19,41,18,90,100])
        report = describe(ids, counts, np.array([2,4,4,3,2]), np.array([1.,-2.,0.,0.,0.]), .5, {})
        self.assertEqual((report['median'], report['zero'], report['selected_median']), (0,3,2))
        self.assertEqual(report['logit_selected'], -.5)
        self.assertEqual(report['margin_adjusted'], -.5)
        self.assertEqual(report['hhi'], .5)
        keys = [(seed,'H','i1d1','hard') for seed in SEEDS]
        shared = overlaps(ids, {key:counts for key in keys})
        self.assertEqual(len(shared), 3)
        self.assertTrue(all(row['nonzero_shared'] == 2 for row in shared))
        repeated = repeated_top(np.arange(20), {key:np.ones(20) for key in keys})
        self.assertEqual(repeated[0]['in_3_seeds'], 10)

    def test_joint_events(self):
        codes = np.array([list(range(8)), [0,1,2,3,4,6,5,7], [1,2,3,0,5,6,4,7]])
        facts = transitions(codes)
        self.assertEqual(facts['modes'][0], [1]*8)
        self.assertEqual(facts['pairs']['hard-D']['add'], [2]*3)
        self.assertEqual(facts['pairs']['hard-random']['net'], 0)
        self.assertEqual(facts['joint']['add'][2][2], 1)
        self.assertEqual(facts['joint']['add'][3][0], 0)
        self.assertEqual(sum(map(sum, facts['joint']['remove'])), 8)
        with self.assertRaises(ValueError):
            transitions(codes + 1)


class Estimation(unittest.TestCase):
    def test_exact_threshold_and_tied_budget(self):
        cal = np.array([2.]*20 + [1.]*380)
        real = [4.,4.] + [0.]*18
        seen = [4.]*20
        held = [1.]*10 + [5.]*10
        rows = np.array([real, seen, held])
        result = endpoint(cal, rows, np.ones((1,20), dtype=int), np.ones((1,400), dtype=int))
        self.assertEqual(result['0.05:fixed:held'][0], .5)
        self.assertEqual(result['0.05:fixed:fpr'][0], .1)
        self.assertEqual(result['matched5:seen'][0], .5)
        self.assertEqual(result['matched5:held'][0], .5)
        self.assertAlmostEqual(result['auroc:seen'][0], .95)
        tied = endpoint(cal, np.ones((3,20)), np.ones((1,20), dtype=int), np.ones((1,400), dtype=int))
        self.assertEqual(tied['0.05:fixed:fpr'][0], 0)
        self.assertEqual(tied['auroc:held'][0], .5)
        self.assertEqual(tied['matched5:held'][0], .05)

    def test_both_bootstrap_paths(self):
        rng = np.random.default_rng(29)
        for size in (21,40,99):
            rows = rng.integers(-4,5,(3,size)).astype(float)
            calibration = rng.integers(-4,5,400).astype(float)
            dev, cal = weights(rng,size,59), weights(rng,400,59)
            computed = endpoint(calibration, rows, dev, cal)
            direct, _ = direct_samples(calibration, rows, dev, cal)
            for name in computed:
                np.testing.assert_allclose(computed[name], direct[name], atol=1e-12, rtol=0)
            delta = rows[2][:,None] - rows[0][None,:]
            credit = (delta > 0) + .5 * (delta == 0)
            np.testing.assert_allclose(computed['auroc:held'], np.einsum('ij,jk,ik->i',dev,credit,dev)/size**2)

    def test_leave_one(self):
        summary = summarize(np.array([[2.,1.,1.], [3.,2.,2.], [-4.,3.,3.]]), np.array([[1,1,1],[3,0,0],[0,0,3]]))
        self.assertEqual(summary['omit'], [-.5,-1.,2.5])
        np.testing.assert_allclose(summary['ci95'], [1.05, 2.95])

    def test_whole_matrix_and_gates(self):
        rng = np.random.default_rng(91)
        scores = {key:(rng.normal(size=400), rng.normal(size=(3, 57)))
                  for key in product(SEEDS, SOURCES, ARMS, METHODS)}
        output, traces = panel_results('57', scores, np.random.default_rng(30), 29)
        self.assertEqual(len(traces), 24)
        stream = np.random.default_rng(30)
        dev, cal, blocks = [weights(stream, size, 29) for size in (57,400,3)]
        series = {key:direct_samples(*values, dev, cal)[0] for key, values in scores.items()}
        check_contrasts(Checks(), {'B':{'comparisons':['hard-D','random-D','hard-random']}, 'seeds':SEEDS},
                        series, blocks[1:], output['paired'], {})
        both = {'989':output, '993':output}
        for pair in ('hard-D', 'hard-random'):
            for source in ('H','W','macro'):
                result = output['paired'][f'{pair}/i1d1/{source}']['matched5:held']
                result.update(mean=.1, omit=[.1,.1,.1])
        self.assertTrue(gates(both)['discuss_design'])
        output['paired']['hard-D/i1d1/W']['matched5:held']['mean'] = 0.
        self.assertFalse(gates(both)['discuss_design'])
        output['paired']['hard-D/i1d1/W']['matched5:held']['mean'] = .1
        output['paired']['hard-random/i1d1/macro']['matched5:held']['omit'][2] = 0.
        self.assertFalse(gates(both)['discuss_design'])
        files = reports(both, dict(selections={'test':{'unique':4}}, overlaps=[{'axis':'seed'}]))
        self.assertEqual(len(files['B10_ENDPOINTS.csv'].splitlines()), 73)
        self.assertEqual(len(files['B10_PAIRED.csv'].splitlines()), 865)


if __name__ == '__main__':
    unittest.main()
