"""Numerical contract tests using tied scores and explicit paired transitions."""
import unittest

import numpy as np

from ar2_data import ARMS, SOURCES
from ar2_stats import equal_fpr, exceed, interaction, resampled, summarize, transition
from ar2_verify import counts, estimate, feature_cut, interpolated


class TestA2(unittest.TestCase):
    def test_ties_and_resampled_calibration(self):
        real = np.array([0.,0.,2.,4.,4.])
        fake = np.array([1.,1.,4.,2.,5.])
        w = np.array([[1,1,1,1,1],[0,1,2,1,1],[5,0,0,0,0]])
        np.testing.assert_allclose(equal_fpr([real,fake],w),interpolated([real,fake],w))
        np.testing.assert_allclose(equal_fpr([real,fake],w)[0], .05)
        for rank in (1,2,5):
            np.testing.assert_array_equal(resampled(real,w,rank),feature_cut(real,w,rank))
        cuts = np.array([0.,2.,4.])
        np.testing.assert_allclose(exceed(fake,cuts,w),counts(fake,cuts,w))

    def test_transfer_is_within_target_and_threshold(self):
        modes = ('fixed0.05','recal0.05','equal5','fixed0.01','recal0.01','auroc')
        roles = ('real','HunyuanVideo','Wan2.1')
        endpoints = {}
        for s in SOURCES:
            for arm in ARMS:
                rates = {}
                for mode in modes:
                    for v in ('original','crf23','crf32'):
                        for t, r in zip(('','H','W'),roles):
                            before = .5 if s == t else .3
                            loss = 0. if v == 'original' else (.02 if s == t else .05)
                            rates[f'{mode}/{v}/{r}'] = np.array([before-loss])
                endpoints[s,arm] = rates
        result = interaction(endpoints)
        np.testing.assert_allclose(result['fixed0.05/crf32/i1d1/macro/J'], .03)
        np.testing.assert_allclose(result['fixed0.05/crf32/i1d1/macro/L_held'], .05)
        np.testing.assert_array_equal(result['fixed0.05/crf32/snn_minus_continuous/macro/J'], 0.)

    def test_conditional_denominator(self):
        out = transition(np.array([1,1,-1,-1]),np.array([1,-1,1,-1]),
                         np.array([0.,0.]),np.array([[1,1,1,1],[0,0,2,2]]),True)
        np.testing.assert_allclose(out['loss_given_clean_hit'],[.5,np.nan])
        np.testing.assert_array_equal(out['clean_hits'], [.5,0])
        np.testing.assert_array_equal(out['new_error']-out['corrected'],[0.,-.5])

    def test_paired_bootstrap(self):
        rs = np.array([[.1,.3,.1,.0],[.3,.2,.4,.2]])
        sw = np.array([[1,1],[0,2],[2,0]])
        main, independent = summarize(rs,sw),estimate(rs,sw)
        for key,want in independent.items():
            np.testing.assert_allclose(main[key],want)


if __name__ == '__main__':
    unittest.main()
