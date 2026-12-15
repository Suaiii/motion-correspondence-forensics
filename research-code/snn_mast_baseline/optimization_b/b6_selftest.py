"""Deterministic acceptance tests that do not read production data."""

import unittest

from b6_analyze import decision_rate, gates, transitions
from b6_verify import matched_direct, roc_point
from readout import fit, predict
import numpy as np


class B6Test(unittest.TestCase):
    def test_training_fit_drops_constant_and_converges(self):
        rng = np.random.default_rng(613)
        x = rng.normal(size=(80,5))
        x[:,4] = 1
        y = x[:,0]+rng.normal(size=80)*.3 > 0
        cfg = dict(l2=.01,constant_scale_floor=1e-12,gradient_tolerance=1e-9,
                   max_newton_steps=80,max_backtracks=40,armijo=.0001)
        weights, diagnostics = fit(x,y,cfg)
        self.assertEqual(weights[0].tolist(),[True,True,True,True,False])
        self.assertLessEqual(diagnostics['gradient_inf'],1e-9)
        self.assertGreater(np.mean((predict(weights,x)>0)==y),.85)

    def test_strict_cutoff_and_interpolated_roc(self):
        scores = np.array([5.,3.,3.,0.])
        weights = np.ones((1,4),dtype=np.int16)
        self.assertEqual(decision_rate(scores,np.array([3.]),weights)[0],.25)
        real = np.r_[np.ones(4),np.zeros(16)]
        fake = np.r_[np.full(5,2.),np.ones(4),np.zeros(11)]
        self.assertAlmostEqual(matched_direct(real,fake,np.ones((1,20),dtype=np.int16))[0],.30)
        expected = float(np.mean(fake[:,None]>real)+.5*np.mean(fake[:,None]==real))
        self.assertAlmostEqual(roc_point(real,fake),expected)

    def test_transition_partition_and_fixed_shared_denominator(self):
        cfg = dict(seeds=[101,103],strict_greater_ranks={'0.05':21})
        rows = np.arange(12).reshape(3,4)
        C = np.zeros(400)
        table = {}
        for i in cfg['seeds']:
            for arm in ('i1d1','i1d0'):
                table[i,'H',arm] = {'O':(C,np.array([0]*4+[1,1,-1,-1]+[-1,1,-1,-1])),
                                    'P':(C,np.array([0]*4+[1,1,-1,-1]+[1,-1,1,-1]))}
                table[i,'W',arm] = {'O':(C,np.array([0]*4+[-1,1,-1,-1]+[1,1,-1,-1])),
                                    'P':(C,np.array([0]*4+[1,-1,1,-1]+[1,1,-1,-1]))}
        data = transitions(cfg,table,rows,np.ones((2,4),dtype=np.int16),np.ones((2,2),dtype=np.int16))
        row = data['H->W/i1d1/0.05']
        self.assertEqual(row['lost_recovered']['count'],2)
        self.assertEqual(row['neither_recovered']['count'],2)
        self.assertEqual(row['new_miss']['count'],2)
        self.assertEqual(row['shared_recovered']['count'],4)
        self.assertEqual(row['shared_missed']['count'],6)
        self.assertEqual(row['denominator'],8)

    def test_gate_fails_development_fpr_cost(self):
        cfg = dict(min_primary=.02,max_each_fpr_increase=.005,max_seen_macro_recall_loss=.02)
        def stat(value):
            return dict(point=value,ci95=[value-.01,value+.01])
        cases = {}
        for arm in ('i1d1','i1d0','arm_difference'):
            for d in ('H','W','macro'):
                for diff in ('P-O','P-Z','Z-O'):
                    cases[f'{arm}/{d}/{diff}'] = {k:stat(.04) for k in
                        ('0.05/fixed/held','0.05/fixed/fpr','0.05/fixed/seen',
                         'matched5/held','0.05/recalibrated/held')}
        panels = {p:{'operating_points':cases} for p in ('989','993')}
        result = gates(cfg,panels)
        self.assertFalse(result['pass_primary'])
        self.assertFalse(result['primary']['fpr_each'])
        self.assertTrue(result['controls']['pre_gate_lower'])


if __name__=='__main__':
    unittest.main()
