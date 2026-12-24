"""Check the full fusion hook against a direct, loop-written replacement on synthetic inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
from replay import hook_score,view,exchange,dose


@torch.inference_mode()
def cpu_score(arm,net,data,ids):
    return torch.cat([net.auxiliary_head(net.temporal_features(data[b])[0]).flatten() for b in ids.split(8)]),None


class SpliceTest(unittest.TestCase):
    def test_full_and_short_microbatch(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from model import Detector
        torch.set_num_threads(2)
        torch.manual_seed(71)
        for discrete in (True,False):
            net = Detector(integrate=True,discrete=discrete).eval().requires_grad_(False)
            x = torch.rand(11,8,7,14,14)
            y = torch.rand_like(x)
            order = torch.arange(11)
            selected = torch.arange(7)*20+8
            baseline = cpu_score(None,net,y,order)[0]
            captured = []
            def capture(_,args):
                captured.append(view(args[0]))
            hook_score(cpu_score,None,net,x,order,capture)
            source = torch.cat(captured)
            captured.clear()
            hook_score(cpu_score,None,net,y,order,capture)
            dest = torch.cat(captured)
            exchanged,empty = [],[]
            for chunk in order.split(8):
                def replace(_,args):
                    return (exchange(args[0],selected,source[chunk][:,1:,selected]),)
                def identity(_,args):
                    return (exchange(args[0],selected[:0],source[chunk][:,1:,:0]),)
                empty.append(hook_score(cpu_score,None,net,y,chunk,identity))
                exchanged.append(hook_score(cpu_score,None,net,y,chunk,replace))
            self.assertTrue(np.array_equal(np.concatenate(empty),baseline.numpy()))
            base = net.input_dynamics
            for i,chunk in enumerate(order.split(8)):
                def brute(z):
                    events = base(z)
                    donor = source[chunk].reshape_as(events)
                    for group in range(7):
                        for t in range(1,8):
                            events[:,t,group,8] = donor[:,t,group,8]
                    return events
                net.input_dynamics = brute
                self.assertTrue(np.array_equal(cpu_score(None,net,y,chunk)[0].numpy(),exchanged[i]))
            measured = dose(dest[:,1:,selected],source[:,1:,selected])
            self.assertGreater(int(measured[:,:,1].sum()),0)
            self.assertLess(int(measured[:,:,1].sum()),11*9604)


if __name__=='__main__':
    unittest.main()
