"""Synthetic gates for full-batch ranking, replay, and restart semantics."""

import copy
import io
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from b9_loss import backward, count, random_positions, ranking, real_positions, rng_state, set_rng


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(459)

    def test_ties_direction_and_tail(self):
        for n in (45,64):
            labels = torch.arange(n).remainder(2).float()
            real,fake = real_positions(labels)
            logits = torch.ones(n,requires_grad=True)
            loss,choice = ranking(logits,real,fake)
            self.assertEqual(count(real),2)
            torch.testing.assert_close(choice,torch.tensor([0,2]))
            reverse = ranking(logits,*real_positions(1-labels))[1]
            torch.testing.assert_close(reverse,torch.tensor([1,3]))
            grad, = torch.autograd.grad(loss,logits)
            self.assertTrue((grad[choice]>0).all())
            self.assertTrue((grad[fake]<0).all())
            self.assertEqual(int(torch.count_nonzero(grad[real])),2)
            good = torch.where(labels==1, 2.,-2.)
            self.assertLess(ranking(good,real,fake)[0],ranking(-good,real,fake)[0])

    def fixture(self, n):
        d = self.device
        model = nn.Sequential(nn.Linear(4,7), nn.BatchNorm1d(7), nn.Dropout(.25), nn.Linear(7,1)).to(d)
        x = torch.randn(n,4,device=d)
        y = torch.arange(n).remainder(2).float()
        return model,x,y

    def test_replay_vs_full_graph_and_lambda_zero(self):
        for n,method,weight in [(45,'hard',.25),(64,'random',.25),(45,'hard',0.)]:
            model,x,y = self.fixture(n)
            other = copy.deepcopy(model)
            initial_rng = rng_state(self.device)
            selected = random_positions(y,101,'H',1) if method=='random' else None
            bce,rank,chosen = backward(model,lambda t:model(t).flatten(),x,y,method,selected,weight)
            after = rng_state(self.device)
            set_rng(initial_rng,self.device)
            logits = torch.cat([other(z).flatten() for z in x.split(8)])
            real,fake = (p.to(self.device) for p in real_positions(y))
            term,exact_selected = ranking(logits,real,fake,selected.to(self.device) if selected is not None else None)
            bces = [F.binary_cross_entropy_with_logits(part,t.to(self.device),reduction='sum')/n
                    for part,t in zip(logits.split(8),y.split(8),strict=True)]
            exact_bce = torch.stack(bces).sum()
            (exact_bce+weight*term).backward()
            torch.testing.assert_close(chosen,exact_selected.cpu())
            torch.testing.assert_close(rank,term)
            torch.testing.assert_close(bce,exact_bce)
            for left,right in zip(model.parameters(),other.parameters(),strict=True):
                torch.testing.assert_close(left.grad,right.grad,rtol=3e-5,atol=3e-7)
            for left,right in zip(model.buffers(),other.buffers(),strict=True):
                torch.testing.assert_close(left,right,rtol=0,atol=0)
            self.assertEqual(model[1].num_batches_tracked.item(),(n+7)//8)
            self.assertLess(len(set((chosen//8).tolist())),(n+7)//8)
            for left,right in zip(rng_state(self.device),after,strict=True):
                if left is not None:
                    torch.testing.assert_close(left,right,rtol=0,atol=0)
            if weight == 0.:
                baseline = copy.deepcopy(other)
                baseline.load_state_dict(copy.deepcopy(model.state_dict()))
                set_rng(initial_rng,self.device)
                baseline.zero_grad(set_to_none=True)
                for xx,yy in zip(x.split(8),y.split(8),strict=True):
                    F.binary_cross_entropy_with_logits(baseline(xx).flatten(), yy.to(self.device),
                                                       reduction='sum').div(n).backward()
                for left,right in zip(model.parameters(),baseline.parameters(),strict=True):
                    torch.testing.assert_close(left.grad,right.grad,rtol=0,atol=0)
                updates = [torch.optim.AdamW(net.parameters()) for net in (model,baseline)]
                for net,opt in zip((model,baseline),updates,strict=True):
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
                for left,right in zip(model.parameters(),baseline.parameters(),strict=True):
                    torch.testing.assert_close(left,right,rtol=0,atol=0)

    def test_checkpoint_and_random_replay(self):
        model,x,y = self.fixture(45)
        opt = torch.optim.AdamW(model.parameters(),lr=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3)
        def step(index):
            before = rng_state(self.device)
            table = random_positions(y,101,'W',index)
            for old,new in zip(before,rng_state(self.device),strict=True):
                if old is not None:
                    torch.testing.assert_close(old,new,atol=0,rtol=0)
            self.assertEqual(len(torch.unique(table)),2)
            self.assertTrue((y[table]==0).all())
            opt.zero_grad(set_to_none=True)
            value = backward(model,lambda t:model(t).flatten(),x,y,'random',table)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            scheduler.step()
            return value
        step(1)
        checkpoint = io.BytesIO()
        torch.save((model.state_dict(),opt.state_dict(),scheduler.state_dict(),rng_state(self.device)),checkpoint)
        expected = step(2)
        end = copy.deepcopy(model.state_dict())
        checkpoint.seek(0)
        weights,optimizer,clock,stream = torch.load(checkpoint,weights_only=True)
        model.load_state_dict(weights)
        opt.load_state_dict(optimizer)
        scheduler.load_state_dict(clock)
        set_rng(stream,self.device)
        actual = step(2)
        for a,b in zip(actual,expected,strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        for k,value in model.state_dict().items():
            torch.testing.assert_close(value,end[k],atol=0,rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(argv=[sys.argv[0]])
