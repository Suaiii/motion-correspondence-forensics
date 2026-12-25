"""Synthetic unit tests and negative controls. Numerical fixtures are never exported."""
import itertools
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from stability_diagnostic import crosscheck
import numpy as np
import clusters
from evidence import ARMS, DIRS, N, PAIRS, S, SEEDS, SHARED, VIEWS
from margins import (joint_changes, event_bounds, event_columns, marginal_bootstrap,
                     tables, tail_bounds, top_bounds)
from read_scores import decisions, make_grid, same_ids, verify_arrays, Scores


def fake_ledger(err,upc):
    v = SimpleNamespace(errors={},cuts={},swaps={},replay={},exchange={},flags={},balance={})
    for i,j,k,t in itertools.product(range(S),range(2),range(2),range(3)):
        a,r = ARMS[k],('real','H','W')[t]
        key = SEEDS[i],DIRS[j],a
        v.cuts[key] = 0
        for m,view in enumerate(VIEWS):
            if i>=3 and m==1 and t==0:
                continue
            v.errors[key+(r,view)] = int(err[i,j,k,m,t].sum())
        if i==0:
            x,y = err[:,j,k,:,t].transpose(1,0,2)
            v.swaps[DIRS[j],a,r] = tuple(int(z.sum()) for z in (~x&y,x&~y,x&y,~x&~y))
            for role in ('real','held'):
                v.balance[DIRS[j],a,role] = dict(P_to_C_l1=1.)
        if i<3:
            v.flags[key] = 0
            for u,mask in zip('UPC',upc[i,j,k,:,t]):
                v.replay[key+(r,u)] = int(mask.sum())
            for u,w in PAIRS:
                x,y = [upc[i,j,k,'UPC'.index(c),t] for c in (u,w)]
                v.exchange[key+(r,u,w)] = int((~x&y).sum()),int((x&~y).sum())
    return v


class TestStability(unittest.TestCase):
    def test_strict_threshold_and_roles(self):
        x = np.array([[0,1,-1],[0,1,-1],[0,-1,1]],dtype='f')
        np.testing.assert_array_equal(decisions(x,0),[[0,1,0],[1,0,1],[1,1,0]])

    def test_strict_majority(self):
        x,y = np.zeros((S,6),bool),np.zeros((S,6),bool)
        x[:8,:2]=True
        y[:8,0]=True
        x[:7,2]=True
        y[:,3]=True
        y[-1,4]=True
        m = clusters.flags(x,y,True)
        self.assertEqual(m['stable_hard'].tolist(),[1,0,0,0,0,0])
        self.assertEqual(m['directional'].tolist(),[0,1,0,0,0,0])
        self.assertEqual(m['seed_flip_residual'].tolist(),[0,0,1,0,1,0])
        self.assertEqual(m['other'].tolist(),[0,0,0,1,0,1])
        self.assertTrue(clusters.flags(x,y,False)['directional'][3])

    def test_cross_change_is_same_video(self):
        masks = np.array([[0,0,0,0,1],[1,1,1,1,1],[0,1,0,1,0],[0,0,1,1,0]],bool)
        x = clusters.cross_signals(*masks)
        self.assertEqual(x['new_cross_only'].tolist(),[1,1,0,1,0])
        self.assertEqual(x['new_cross_strict'].tolist(),[1,0,0,0,0])
        self.assertEqual(x['new_both'].tolist(),[0,0,1,0,0])
        self.assertEqual(x['cross_only_crf32'].tolist(),[1,1,0,0,1])

    def test_binary_triples(self):
        for bits in itertools.product((0,1),repeat=9):
            u,p,c = np.asarray(bits,bool).reshape(3,3)
            def pair(x,y):
                return int((~x&y).sum()),int((x&~y).sum())
            both,lo,hi = joint_changes(pair(u,p),pair(u,c),pair(c,p))
            self.assertEqual(both,((u!=p)&(u!=c)).sum())
            self.assertTrue(lo<=(u&~p&~c).sum()<=hi)

    def test_bad_rows(self):
        for arr in ([3,1,2],[1,1,2],[1,2],[1.,2.,3.]):
            with self.assertRaises(ValueError):
                same_ids(arr,[1,2,3])

    def test_grid_join_and_negative_labels(self):
        entries = []
        for i in range(4576):
            p = i-400
            role = 'real' if i<400 else ('Wan2.1','real','HunyuanVideo')[p%3]
            entries.append(dict(row=i,role=role,label=int(role!='real'),sample_id=f'v{i}',
                                ancestor_id=i-400 if i<400 else p//3,
                                split='calibration' if i<400 else 'development_test' if p<2979 else 'train'))
        idx = np.arange(400,400+N*3,dtype=np.int64)
        _,_,ix,_ = make_grid(entries[::-1],idx)
        self.assertEqual(ix[:,0].tolist(),[1,2,0])
        entries[400]['label']=0
        with self.assertRaises(ValueError):
            make_grid(entries,idx)
        entries[400]['label']=1
        entries[400]['ancestor_id']=1
        with self.assertRaises(ValueError):
            make_grid(entries,idx)

    def test_all_marginal_tail_bounds_exhaustive(self):
        bins = {}
        for bits in itertools.product((0,1), repeat=9):
            mat = np.array(bits).reshape(3,3)
            c = tuple(mat.sum(0))
            for t in (1,2,3):
                bins.setdefault((c,t),set()).add(int((mat.sum(1)>=t).sum()))
        for (c,t),observed in bins.items():
            self.assertEqual(tail_bounds(3,sum(c),c,c,t),(min(observed),max(observed)))

    def test_concentration_and_reference(self):
        data = np.array([4,2,0,0])
        result = clusters.concentration(data)
        self.assertAlmostEqual(result['hhi'],5/9)
        self.assertAlmostEqual(result['effective_ancestors'],9/5)
        self.assertIsNone(clusters.concentration(data*0)['hhi'])
        x = np.array([[1,0],[1,0],[1,0]],bool)
        y = clusters.seed_reference(x)
        self.assertEqual(y['common'],1)
        self.assertEqual(y['expected_common'],.25)
        self.assertEqual(y['expected_pair_agree_error_pct'],25.)

    def test_Monte_Carlo_whole_ancestor(self):
        b = clusters.Resample(5,1000)
        x = np.array([True,False,True,False,False])
        for p in (x,~x):
            b.add('a','d','r','v','m',p)
        data = b.summarize()
        rng = np.random.default_rng(5107103)
        w = rng.multinomial(5,np.ones(5)/5,size=1000)
        draws = [x[np.repeat(np.arange(5),v)].mean()*100 for v in w]
        self.assertAlmostEqual(data[0]['lo_pct'],np.quantile(draws,.025))
        self.assertAlmostEqual(data[0]['lo_pct']+data[1]['hi_pct'],100.)
        self.assertEqual(marginal_bootstrap(4,2),(0,4))
        self.assertEqual(marginal_bootstrap(989,989),(989,989))
        self.assertEqual(marginal_bootstrap(989,0),(0,0))

    def test_unequal_unknown_columns_and_disjoint_reference(self):
        rng = np.random.default_rng(133)
        raw = rng.random((S,N)) < .80
        crf = rng.random((S,N)) < .90
        for event,mask in clusters.transitions(raw,crf).items():
            cols = [event_columns(int(x.sum()),int(y.sum()) if j<3 else None,event)
                    for j,(x,y) in enumerate(zip(raw,crf))]
            total = int(mask.sum())
            for k in (10,20,50):
                lo,hi = top_bounds(total,cols,k)
                self.assertTrue(lo<=np.sort(mask.sum(0))[-k:].sum()<=hi)
            bounds = event_bounds(total,cols)
            lo,hi = bounds['majority']
            self.assertTrue(lo<=(mask.sum(0)>=8).sum()<=hi)
        t = np.zeros((11,5),bool)
        t[:6,0]=True
        t[:5,1]=True
        t[:,2]=True
        groups = clusters.reference_strata(t,t)['other_seeds_crf32']
        self.assertEqual(groups['majority'].tolist(),[1,0,0,0,0])
        self.assertEqual(groups['unanimous'].tolist(),[0,0,1,0,0])

    def test_end_to_end_and_wrong_role(self):
        rng = np.random.default_rng(101)
        err = rng.random((S,2,2,2,3,N))<np.array([.05,.72,.81])[:,None]
        upc = np.repeat(err[:3,:,:,1:2],3,axis=3)
        upc[:,:,:,1:3] ^= (rng.random(upc[:,:,:,1:3].shape)<.05)
        frozen = fake_ledger(err,upc)
        verify_arrays(err,upc,frozen)
        result = clusters.analyze(err,upc,clusters.Resample(draws=31))
        crosscheck(result,tables(frozen))
        for train,held,j,t in [('H','W',0,2),('W','H',1,1)]:
            rows = {r['event']:r for r in result['histograms']
                    if (r['train'],r['arm'],r['role'])==(train,'i1d1','held')}
            self.assertEqual({r['target'] for r in rows.values()},{held})
            unseen = err[:,j,0,1,t]
            seen = err[:,1-j,0,1,t]  # Same target row, only the training source changes.
            self.assertEqual(rows['crf32']['k14'],int(unseen.all(0).sum()))
            actual = [rows['cross_only_crf32'][f'k{i}'] for i in range(S+1)]
            expected = np.bincount((unseen & ~seen).sum(0),minlength=S+1)
            np.testing.assert_array_equal(actual,expected)
        with self.assertRaises(ValueError):
            verify_arrays(err[:,:,:,:,[0,2,1]],upc,frozen)
        upc[0,0,0,0,2,5] ^= True
        with self.assertRaises(ValueError):
            verify_arrays(err,upc,frozen)

    def test_missing_data_never_returns_a_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            ev = SimpleNamespace(roots={},ctl={'read_only':{'source_index':{'989':{'file':'x','sha256':'n/a'}},'panel_path':'p'}})
            with self.assertRaises(FileNotFoundError):
                Scores(Path(tmp),ev).load()


if __name__=='__main__':
    unittest.main()
