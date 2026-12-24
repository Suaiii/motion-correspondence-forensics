"""Synthetic only. Run locally with the shared baseline directory on PYTHONPATH."""
import unittest
import numpy as np
import torch

from ar6_core import CONDITIONS, PAIRS, indices, negative, tier
from ar6_audit import coverage
from ar6_layers import reduce_trace
from ar6_replay import controls, validate_t0
from ar6_trace import TraceDetector, STEPS, P, INV, dynamics, compact, reorder
import ar6_stats as s
import ar6_verify as v


def predict(arm,model,batch):
    z,_ = model.temporal_features(batch)
    return model.auxiliary_head(z).flatten(),None


class Frozen(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def test_controls(self):
        self.assertEqual(P,(0,3,6,2,5,1,7,4))
        self.assertEqual(CONDITIONS,v.MODES)
        self.assertEqual(PAIRS,v.PAIRS)
        for discrete in (True,False):
            model = TraceDetector(True,discrete,width=16,channel_width=3,depth=8,block_scale=2).eval()
            before = {k:v.clone() for k,v in model.state_dict().items()}
            batch = torch.rand(3,8,7,14,14)
            ref = predict(None,model,batch)[0]
            a = torch.arange(196).expand(3,6,-1).clone()
            b = a.clone()
            a[0,:,15],b[0,:,15] = 14,16
            a[1,2,195],b[1,2,195] = 181,194
            self.assertTrue(all(controls(model,predict,None,batch,ref,[a,b]).values()))
            data = compact(model,predict,None,batch,a,b,ref)
            self.assertEqual(data['logits'].shape,(3,8))
            self.assertFalse(data['mad'][2,5:].any())
            self.assertFalse(data['mad'][:,4,:STEPS.index('head_mean')].any())
            self.assertFalse(data['mad'][:,1,0].any())
            self.assertTrue(data['mad'][:,1,1].any())
            self.assertTrue(data['mad'][:,6,1].any())
            self.assertFalse(data['mad'][:,2,:,:2].any())
            names,diag,nmain = reduce_trace(dict(zip(STEPS,range(len(STEPS)))),data,[0.,1.])
            self.assertTrue((diag[:,:,:nmain,4].sum(-1)<=1).all())
            self.assertTrue((diag[:,:,names.index('logit'),0]==data['end'][:,:,1]).all())
            self.assertTrue(all(torch.equal(t,before[k]) for k,t in model.state_dict().items()))
            self.assertIsNone(model.mode)

    @torch.inference_mode()
    def test_recurrence_against_scalar(self):
        for spiking in (False,True):
            m = TraceDetector(True,spiking,width=8,channel_width=1,depth=8).eval()
            x = torch.zeros(1,8,7,1,14,14)
            x[0,:,0,0,0,1] = torch.tensor([.75,.625,.375,-.5,.75,.125,.25,.625])
            for mode in ('T0','T2','T1','T1_restore','T3'):
                z = dynamics(m,x,mode)
                seq = P if mode in ('T1','T1_restore') else range(8)
                state, act = [],[]
                for j,index in enumerate(seq):
                    h = 0 if j==0 or mode=='T2' else state[-2 if mode=='T3' and j>1 else -1]
                    potential = float(x[0,index,0,0,0,1])+.5*h
                    a = min(4,max(0,int(np.floor(potential+.5)) if spiking else potential))/4
                    state.append(potential-a)
                    act.append(a)
                use = INV if mode=='T1_restore' else range(8)
                for key,ref in [('u',state),('activation',act)]:
                    np.testing.assert_array_equal(z[key][0,:,0,0,0,1],[ref[t] for t in use])
            pos = torch.arange(196).expand(1,6,-1).clone()
            pos[0,0,0]=1
            result = dynamics(m,x,'aligned',pos)
            self.assertGreater(result['history'][0,2,0,0,0,0],0)
            self.assertEqual(result['history'][0,2,0,0,0,0],result['u'][0,1,0,0,0,1])
            self.assertTrue(torch.equal(x,reorder(reorder(x,P),INV)))
            with self.assertRaises(ValueError):
                dynamics(m,x,'sham',pos[:,:5])

    def test_coverage(self):
        a = np.broadcast_to(np.arange(196),(3,6,196)).copy()
        b = a.copy()
        a[1,[1,5],7]=6
        b[1,[1,5],7]=8
        a[2,:,1:3]=[0,1]
        b[2,:,1:3]=[2,3]
        counts,n = coverage(a,b,a!=np.arange(196))
        self.assertEqual(n['moved'].tolist(),[0,2,12])
        self.assertEqual(n['first_p'].tolist(),[0,1,2])
        self.assertEqual(n['repeated_p'].tolist(),[0,1,10])
        self.assertEqual(counts['repeated_p'][1,-1],1)
        self.assertEqual(n['aligned_unique_pair'].tolist(),[0,1,2])
        self.assertEqual(tier([0,1,11,12,1176]).tolist(),[0,1,1,2,2])
        with self.assertRaises(ValueError):
            coverage(a,b,np.zeros_like(a,bool))

    def test_bad_rows(self):
        self.assertEqual(negative(np.arange(400)),4)
        for wrong in ([0,1,1],[1,0,2],[0,2],[.0,1.,2.]):
            with self.assertRaises(ValueError):
                indices(wrong,[0,1,2],'identity')

    def test_archived_scores(self):
        cal = np.arange(400,dtype=float)
        dev = np.array([-.25,379,395,500.])
        validate_t0([cal,dev],[cal,dev])
        with self.assertRaises(ValueError):
            validate_t0([cal,dev+1e-8],[cal,dev])
        with self.assertRaises(ValueError):
            validate_t0([cal,dev-.1],[cal,dev])

    def test_ties_and_resampling(self):
        rng = np.random.default_rng(98)
        for size in (23,40):
            def weights(n):
                return np.vstack([np.ones(n,int),rng.multinomial(n,[1/n]*n,32)]).astype(np.int32)
            w,cw = weights(size),weights(400)
            for limit in (1,9,500):
                cal = rng.integers(limit,size=400).astype(np.float32)
                scores = rng.integers(limit,size=(3,size)).astype(np.float32)
                got = s.operating(scores,w,s.cut_draws(cal,cw))
                expected,_,_ = v.metrics(cal,scores,w,cw)
                self.assertEqual(got.keys(),expected.keys())
                for key,x in got.items():
                    np.testing.assert_allclose(x,expected[key],atol=1e-12,rtol=0)
                if limit==1:
                    self.assertAlmostEqual(got['equal5|held'][0],.05)
                    self.assertEqual(got['auroc|held'][0],.5)
                    self.assertEqual(got['0.05|fixed|held'][0],0.)

    def test_exchange_and_gate(self):
        old = np.array([[0,1,1,0],[1,1,1,0],[0,0,0,1]])
        new = np.array([[1,0,1,0],[0,1,1,0],[1,1,1,0]])
        base = dict(contrast='T0-T2',source='H',arm='i1d1')
        rows,flags = [],{}
        s.transfers(base,new,old,[.5,1],[.5,1],np.zeros_like(old),np.zeros_like(old),np.ones((1,4),int),rows,flags)
        self.assertEqual([(r['gain'],r['loss']) for r in rows if r['tier']=='all'][:3],
                         [(1,1),(0,1),(3,1)])
        data = {(n,k):np.zeros((3,2),int) for n in (989,993) for k in ('held','fpr','seen')}
        data[989,'held'][:]=20
        data[993,'held'][0,0]=1
        data[989,'fpr'][0,1]=14
        self.assertTrue(s.gate(data,.0001)['passed'])
        data[989,'fpr'][0,1]=15
        self.assertFalse(s.gate(data,.0001)['passed'])
        data[989,'held'][0,0]-=2
        self.assertFalse(s.gate(data,.0001)['checks']['held_macro'])
        self.assertEqual(s.gate(data,0)['checks'],v.gate(data,0))


if __name__ == '__main__':
    unittest.main()
