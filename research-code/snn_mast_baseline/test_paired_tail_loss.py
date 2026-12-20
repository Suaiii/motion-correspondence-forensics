import unittest

import torch

from paired_tail_loss import hard_reals, tail_loss


class TestTail(unittest.TestCase):
    def test_exclude_fakes_and_resolve_ties(self):
        idx = hard_reals(torch.tensor([8., 4., 4., 3.]), torch.tensor([1, 0, 0, 0]))
        self.assertEqual(idx.tolist(), [1])

    def test_disagreement_excluded_gradient_correct_and_teacher_frozen(self):
        fake = torch.tensor([-2., -2.], requires_grad=True)
        real = torch.tensor([1.], requires_grad=True)
        fq = torch.tensor([[.9, .8], [.9, .2]], requires_grad=True)
        rq = torch.tensor([[.3, .4]], requires_grad=True)
        loss, rate = tail_loss(fake, real, fq, rq)
        loss.backward()
        self.assertEqual(rate.item(), .5)
        self.assertLess(fake.grad[0].item(), 0)
        self.assertEqual(fake.grad[1].item(), 0)
        self.assertGreater(real.grad.item(), 0)
        self.assertIsNone(fq.grad)
        self.assertIsNone(rq.grad)
        self.assertAlmostEqual(loss.item(), .2 * torch.nn.functional.softplus(torch.tensor(3.)).item())

    def test_empty_or_unreliable_pairs(self):
        for n in (0, 2):
            fake = torch.ones(n, requires_grad=True)
            loss, active = tail_loss(fake, torch.ones(2), torch.zeros(n, 2), torch.ones(2, 2))
            loss.backward()
            self.assertEqual((loss.item(), active.item(), fake.grad.abs().sum().item()), (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
