"""No archived data or CUDA required."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import unittest
import numpy as np
import torch
from contract import STEPS,same
from intervention import select,exchange,dose,means,replay_check,view


class Test(unittest.TestCase):
    def test_selection(self):
        x = np.full((798,7,20),0.125)
        x[:,:,[2,4,6,7]] += (np.arange(798)%2)[:,None,None]*.25
        x[399:,:,[2,4]] += .25
        ids,rows = select(x)
        self.assertTrue(np.array_equal(ids%20,np.tile([[2],[4]],(1,7))))
        self.assertTrue(all(r['eligible']==4 and r['distance']==0 for r in rows))
        x[399:,:,4] -= .25
        self.assertTrue((select(x)[0][1]%20==4).all())
        with self.assertRaises(ValueError):
            select(x[:797])
        with self.assertRaises(ValueError):
            select(np.ones_like(x))

    def test_exchange(self):
        z = torch.zeros(24,140,14,14)
        view(z)[:,0] = .25
        ids = torch.arange(7)*20+torch.arange(7)
        src = torch.ones(3,7,7,14,14)
        src[1]=.5
        src[2]=0
        self.assertTrue(torch.equal(exchange(z,ids[:0],src[:,:,:0]),z))
        b = view(exchange(z,ids,src))
        self.assertTrue(torch.equal(b[:,0],view(z)[:,0]))
        self.assertFalse(view(z)[:,1:].any())
        ref = view(z).clone()
        for i,k in enumerate(ids):
            ref[:,1:,k] = src[:,:,i]
        self.assertTrue(torch.equal(b,ref))
        obs = dose(view(z)[:,1:,ids],src)
        self.assertEqual(obs[0,:,0].sum(),9604)
        self.assertEqual(obs[1,:,0].sum(),4802)
        self.assertEqual(obs[2,:,1].sum(),0)
        self.assertEqual(obs[0,0,5],STEPS)
        self.assertEqual(means(z).sum(),0)
        self.assertEqual(means(b.flatten(0,1)).sum(),10.5)

    def test_rows_and_replay(self):
        with self.assertRaises(ValueError):
            same([0,2,1],[0,1,2],'shuffled')
        with self.assertRaises(ValueError):
            same([0,1,1],[0,1,1],'duplicate')
        x = np.array([.3,.4,.8])
        replay_check(x,x,[.4,.8],[.4,.8])
        with self.assertRaises(ValueError):
            replay_check(x+1e-8,x,[.4,.8],[.4,.8])
        with self.assertRaises(ValueError):
            replay_check(x,x,[.4,.8],[.39999999,.8])

    def test_actual_detector(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from model import Detector
        torch.manual_seed(101)
        for arm in (False,True):
            net = Detector(integrate=True,discrete=arm).eval().requires_grad_(False)
            x = torch.rand(1,8,7,14,14)
            ids = torch.arange(7)*20+2
            values = []
            def spy(_,args):
                values.append(args[0].clone())
            h = net.fusion.register_forward_pre_hook(spy)
            baseline = net.temporal_features(x)[0]
            clean = net.temporal_features(1-x)[0]
            subset = view(values[1])[:,1:,ids]
            def patch(_,args):
                return (exchange(args[0],ids,subset),)
            j = net.fusion.register_forward_pre_hook(patch)
            changed = net.temporal_features(x)[0]
            j.remove()
            h.remove()
            self.assertTrue(torch.equal(values[0],values[2]))
            self.assertTrue(torch.equal(baseline,net.temporal_features(x)[0]))
            self.assertTrue(torch.isfinite(changed).all() and torch.isfinite(clean).all())
            self.assertTrue((view(values[0])[:,1:,ids]!=subset).any())


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
