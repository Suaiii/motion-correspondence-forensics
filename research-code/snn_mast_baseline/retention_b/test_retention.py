"""Acceptance on synthetic batches only. No use of any calibration or development rows."""

from copy import deepcopy
import io
import unittest

from retention import CONDITIONS, require
import torch
from torch.nn import functional

import b9_loss
import b11_loss
from b11_verify import analytical, compare


def synthetic(device):
    torch.manual_seed(21211)
    torch.set_num_threads(2)
    maximum = dict(loss=0., gradient=0., legacy=0.)
    cases = []
    for size, real in ((64, 32), (45, 22), (45, 23)):
        labels = torch.tensor([0.] * real + [1.] * (size-real), dtype=torch.float64)
        logits = torch.linspace(-2., 2., size, dtype=torch.float64, device=device)
        logits[[1, 17, 20]] = 3.
        logits[10] = 1.
        for label, (method, guard) in CONDITIONS.items():
            values = logits.clone().requires_grad_(True)
            terms = b11_loss.backward(torch.nn.Identity(), lambda batch: batch, values, labels, method, guard=guard)
            reference = analytical(logits.cpu().numpy(), labels.numpy(), method, guard=guard)
            loss, gradient = compare(terms, values.grad, reference)
            maximum['loss'] = max(loss, maximum['loss'])
            maximum['gradient'] = max(gradient, maximum['gradient'])
            require(terms.positions.tolist() == ([] if label == 'D' else [1, 17]) and
                    (terms.guard.item() > 0) == (label == 'hard+G'), 'Wrong loss switch or tie')
            legacy = logits.clone().requires_grad_(True)
            if label == 'D':
                for chunk, target in zip(legacy.split(8), labels.split(8), strict=True):
                    (functional.binary_cross_entropy_with_logits(chunk, target.to(device), reduction='sum')/size).backward()
            else:
                b9_loss.backward(torch.nn.Identity(), lambda batch: batch, legacy, labels, 'hard')
            expected = legacy.grad.clone()
            if guard:
                expected[:real] += .5 * logits[:real].relu() / real
                _, no_guard = b11_loss.logit_vjp(logits, labels, method, guard=False)
                require(values.grad[10] > no_guard[10] and torch.equal(values.grad[real:], no_guard[real:]),
                        'All-real guard or fake leakage')
            maximum['legacy'] = max(maximum['legacy'], float((expected-values.grad).abs().max()))
            cases.append([size, real, label, method, guard, terms.positions.tolist(), float(terms.guard)])
    require(max(maximum.values()) <= 1e-10, 'Gradient gate')
    for label, (method, guard) in CONDITIONS.items():
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(.25),
                                    torch.nn.Linear(4, 1), torch.nn.Flatten(0)).double().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 10)
        clips = torch.randn(45, 3, dtype=torch.float64, device=device)
        start = b9_loss.rng_state(device)
        other = deepcopy(model)
        joined = torch.cat([other(chunk) for chunk in clips.split(8)])
        direct = b11_loss.effective(joined, labels, method, guard=guard)
        direct.total.backward()
        stream = b9_loss.rng_state(device)
        b9_loss.set_rng(start, device)

        def step():
            optimizer.zero_grad(set_to_none=True)
            result = b11_loss.backward(model, model, clips, labels, method, guard=guard)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            return result

        torch.nn.utils.clip_grad_norm_(other.parameters(), 1., error_if_nonfinite=True)
        step()
        for left, right in zip(model.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(left.grad, right.grad, atol=1e-10, rtol=0)
        for left, right in zip(model.buffers(), other.buffers(), strict=True):
            require(torch.equal(left, right), 'BN replay')
        for left, right in zip(stream, b9_loss.rng_state(device), strict=True):
            if left is not None:
                require(torch.equal(left, right), 'RNG replay')
        checkpoint = io.BytesIO()
        torch.save((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), stream), checkpoint)
        wanted = step()
        final_state = deepcopy(model.state_dict())
        checkpoint.seek(0)
        weights, history, clock, saved = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(weights)
        optimizer.load_state_dict(history)
        scheduler.load_state_dict(clock)
        b9_loss.set_rng(saved, device)
        actual = step()
        require(all(torch.equal(left, right) for left, right in zip(wanted, actual, strict=True)) and
                all(torch.equal(value, final_state[key]) for key, value in model.state_dict().items()), 'Resume drift')
    return dict(cases=cases, maximum=maximum, checkpoint=list(CONDITIONS), device=device.type)


class Contract(unittest.TestCase):
    def test_acceptance(self):
        self.assertEqual(len(synthetic(torch.device('cpu'))['cases']), 9)

    def test_invalid(self):
        for labels in (torch.ones(45), torch.arange(45)):
            with self.assertRaises(ValueError):
                b11_loss.effective(torch.ones(45), labels, 'hard', guard=True)


if __name__ == '__main__':
    unittest.main()
