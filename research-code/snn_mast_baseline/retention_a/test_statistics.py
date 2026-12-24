"""Small hand-computable null, tied-boundary and exchange examples."""
import unittest
import numpy as np
from stats import aggregate,decision,endpoint,equal_fpr,errors,exceed,interval,ranked


class Test(unittest.TestCase):
    def test_exchanges(self):
        # 1 gained real correction, 2 held gains, one held loss, seen gains excluded.
        a = np.array([[1,0,0,0],[0,0,0,0],[0,1,0,0]],bool)
        b = np.array([[0,0,0,0],[1,1,1,1],[1,0,0,1]],bool)
        e = errors(a,b)
        self.assertEqual([e[k] for k in ('fp_added','fp_corrected','held_found','held_lost','seen_found','net','denominator','gain_pp')],
                         [0,1,2,1,4,2,8,25])
        self.assertEqual(errors(b,a)['gain_pp'],-25)

    def test_ties(self):
        w = np.array([[1,1,1,1],[0,0,3,1],[3,0,0,1]])
        x = np.array([2.,2.,1.,0.])
        self.assertTrue(np.array_equal(ranked(x,w,2),[2,1,2]))
        np.testing.assert_allclose(exceed(x,w,2),0)
        np.testing.assert_allclose(exceed(x,w,np.array([1,0,1])),[.5,.75,.75])
        r = equal_fpr([x,x,np.array([2.,3.,0.,1.])],w)
        np.testing.assert_allclose(r[:2],.05)
        self.assertAlmostEqual(r[2,0],.275)

    def test_whole_seed(self):
        x = np.array([[0,1,1],[2,2,2],[4,3,3]])
        sw = np.array([[1,1,1],[3,0,0],[0,0,3]])
        r = interval(x,sw)
        self.assertEqual(r['point'],2)
        self.assertAlmostEqual(r['lo'],1.05)
        self.assertAlmostEqual(r['hi'],2.95)
        self.assertEqual(r['omit101'],3)

    def test_independent_draws(self):
        import stats,verify
        rng = np.random.default_rng(1123)
        main = np.random.default_rng(5107103)
        audit = np.random.default_rng(5107103)
        w,cw,sw = [stats.weights(n,main) for n in (23,400,3)]
        ids,cids,sids = [verify.expanded(audit,n) for n in (23,400,3)]
        res,raw,rows = [],{},[]
        for cell in stats.CELLS:
            y = rng.integers(0,20,size=(3,3,23)).astype('f')
            cal = rng.integers(0,20,size=400).astype('f')
            res.append(endpoint(y,cal,w,cw))
            raw[cell] = verify.audit_logits(y,cal,ids,cids)
        cube = np.array(res).reshape(3,2,2,5,3,3,len(w))
        aggregate(23,cube,sw,rows)
        gap,num = verify.audit_intervals(rows,raw,sids)
        self.assertLess(gap,1e-10)
        self.assertEqual(num,18900)

    def test_fp32_csv_and_strict_ties(self):
        import verify
        cal = np.full(400,np.float32(1.1746728420257568))
        s = np.full((3,3,5),cal[0])
        self.assertNotEqual(float(str(cal[0])),float(cal[0]))
        rows,counts = {},{}
        for mode in ['fixed5','fixed1']:
            for c in 'UPC':
                counts[5,'test',mode,c] = dict(fp=0,seen_hit=0,held_hit=0,threshold=str(cal[0]))
            for i,j in [('U','P'),('C','P'),('U','C')]:
                rows[5,'test',mode,i,j] = dict(fp_added=0,fp_corrected=0,seen_found=0,seen_lost=0,held_found=0,held_lost=0)
        verify.check_counts(s,cal,'test',5,rows,counts)
        counts[5,'test','fixed5','U']['threshold'] = str(np.nextafter(cal[0],np.float32(2)))
        with self.assertRaises(ValueError):
            verify.check_counts(s,cal,'test',5,rows,counts)

    def test_null_and_gate(self):
        cal = np.arange(400)/400
        w = np.ones((3,15),dtype=np.int32)
        cw = np.ones((3,400),dtype=np.int32)
        sw = np.ones((3,3),dtype=np.int32)
        x = np.random.default_rng(2).random((3,15))
        r = endpoint(np.stack([x,x,x]),cal,w,cw)
        self.assertEqual(r.shape,(5,3,3,3))
        cube = np.tile(r,(3,2,2,1,1,1,1))
        rows = []
        aggregate(989,cube,sw,rows)
        self.assertFalse(decision(rows)['screen_pass'])
        self.assertEqual(len(rows),900)
        for j in rows:
            if j['metric']=='gain_pp':
                self.assertEqual(j['point'],0)
        cube[:,:,0,0,1,2] += .02
        rows = []
        aggregate(989,cube,sw,rows)
        self.assertTrue(decision(rows)['screen_pass'])
        self.assertTrue(decision(rows)['positive_interaction_lower'])
        cube[:,:,0,0,1,0] += .006
        rows = []
        aggregate(989,cube,sw,rows)
        self.assertFalse(decision(rows)['screen_pass'])


if __name__=='__main__':
    unittest.main()
