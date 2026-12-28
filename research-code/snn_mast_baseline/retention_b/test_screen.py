"""Development-screen tests using artificial row IDs, ties and paired perturbations."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from retention import CELLS
from recheck import recheck, verify_decision
from screen import FPR, HELD, MATCHED, SEEN, decision, load, panel, tables


class ScreenTests(unittest.TestCase):
    def test_cohort_and_intervals(self):
        generator = np.random.default_rng(222)
        calibration = np.arange(400)
        layout = generator.permutation(np.arange(500, 500 + 3*993)).reshape(3, -1)
        development = np.sort(layout.ravel())
        layouts = {989:layout[:, :989], 993:layout}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in CELLS:
                (root/name).mkdir()
                path = root/name/'scores.npz'
                ids = generator.permutation(development)
                logits = generator.integers(-4, 5, len(ids)).astype(float)
                logits[np.isin(ids, layout[1])] += 4
                np.savez(path, cal_indices=generator.permutation(calibration), calibration=np.arange(400)//50-4,
                         dev_indices=ids, original=logits)
            rng = np.random.default_rng(202612242)
            panels = {size:panel(root, calibration, development, axis, rng, 37) for size, axis in layouts.items()}
            checks = recheck(root, calibration, layouts, panels, 37)
            verify_decision(checks, panels, decision(panels))
            self.assertLessEqual(checks.maximum, 1e-12)
            result = tables(panels)
            self.assertEqual([len(items) for items in result.values()], [144, 144, 864])
            for row in result['endpoints.csv']:
                self.assertEqual(row['cal_fp'], 0)
                self.assertEqual(row['threshold'], 3)
                self.assertEqual(row['seen'] > row['held'], row['train'] == 'H')
            panels[989]['switches'][211, 'H', 'i1d1', 'hard+G-D'][0][0][0] += 1
            with self.assertRaisesRegex(ValueError, 'changes'):
                recheck(root, calibration, layouts, panels, 37)
            ids[1] = ids[0]
            np.savez(path, cal_indices=calibration, calibration=calibration, dev_indices=ids, original=logits)
            with self.assertRaisesRegex(ValueError, 'cohort'):
                load(path, calibration, development, layout, 'W')

    def test_screen_and_increment_are_distinct(self):
        positive = {'mean':.02, 'ci95':[.00001, .04], 'positive':2}
        macro = {HELD:positive, SEEN:{'mean':-.02}}
        direction = {FPR:{'mean':.005}, HELD:positive, MATCHED:positive}
        paired = {'hard+G-D/i1d1/macro':macro, 'hard+G-D/i1d1/H':direction,
                  'hard+G-D/i1d1/W':deepcopy(direction), 'hard+G-hard/i1d1/W':{FPR:{'mean':-.0001}}}
        sample = {989:{'paired':paired}, 993:{'paired':{'hard+G-D/i1d1/macro':{HELD:{'mean':0.}}}}}
        self.assertTrue(decision(sample)['G_credit'])
        paired['hard+G-hard/i1d1/W'][FPR]['mean'] = 0.
        self.assertTrue(decision(sample)['primary_pass'])
        self.assertFalse(decision(sample)['G_credit'])
        paired['hard+G-hard/i1d1/W'][FPR]['mean'] = -.0001
        for field, value in [('mean', .01999), ('ci95', [0., .04]), ('positive', 1)]:
            modified = deepcopy(sample)
            modified[989]['paired']['hard+G-D/i1d1/macro'][HELD][field] = value
            self.assertFalse(decision(modified)['primary_pass'])
            self.assertFalse(decision(modified)['G_credit'])
        for metric, value in [(MATCHED, 0.), (FPR, .005001), (HELD, -1e-4)]:
            modified = deepcopy(sample)
            modified[989]['paired']['hard+G-D/i1d1/W'][metric] = {'mean':value}
            self.assertFalse(decision(modified)['primary_pass'])


if __name__ == '__main__':
    unittest.main()
