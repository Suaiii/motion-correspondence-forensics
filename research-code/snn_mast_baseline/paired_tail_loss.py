"""Candidate training loss. Call per held-out training fold, never on calibration or test.

teacher_percentiles[i, v] is the training-real percentile of row i for view v,
from a teacher fitted without this ancestor's fold. The caller owns provenance
and the base loss. Student logits must retain gradients, including hard reals.
"""
import math

import torch
from torch.nn.functional import softplus


def hard_reals(previous_logits, labels, fraction=.05):
    """Return fold-local indices once per epoch, outside the microbatch loop."""
    if previous_logits.ndim != 1 or labels.shape != previous_logits.shape:
        raise ValueError('Expected aligned vectors')
    if not 0 < fraction <= 1 or not torch.isfinite(previous_logits).all():
        raise ValueError('Invalid fraction or scores')
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError('Labels must be 0 or 1')
    real = torch.where(labels == 0)[0]
    order = torch.argsort(previous_logits.detach()[real], descending=True, stable=True)
    return real[order[:math.ceil(fraction * real.numel())]]


def tail_loss(fake, real, fake_q, real_q, *, uniform=False):
    """Compare one fake minibatch with its fold's selected hard reals.

    The mean is over all offered pairs. No division by the sum of weights.
    Returns the additive term before lambda and the fraction of active pairs.
    """
    for scores, q in ((fake, fake_q), (real, real_q)):
        if scores.ndim != 1 or q.shape != (len(scores), 2) or not scores.is_floating_point():
            raise ValueError('Expected float logits [n] and two percentiles per sample')
        if not torch.isfinite(scores).all() or not ((q >= 0) & (q <= 1)).all():
            raise ValueError('Invalid score or percentile')
    if not fake.numel() or not real.numel():
        return (fake.sum() + real.sum()) * 0, fake.new_zeros(())
    with torch.no_grad():
        margin = fake_q[:, None, :] - real_q[None, :, :]
        w = margin.amin(-1).clamp_min(0).to(fake)
        if uniform:
            w = torch.ones_like(w)
    return (w * softplus(real[None, :] - fake[:, None])).mean(), (w > 0).float().mean()
