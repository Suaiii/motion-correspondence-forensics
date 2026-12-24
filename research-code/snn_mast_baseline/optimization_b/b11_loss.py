"""Full effective-batch ranking and real guard, with B9-order microbatch replay."""

from typing import NamedTuple

import torch
from torch.nn import functional

from b9_loss import MICRO, WEIGHT, count, ranking, real_positions, rng_state, set_rng


GUARD_WEIGHT = .25


class Terms(NamedTuple):
    total: torch.Tensor
    bce: torch.Tensor
    rank: torch.Tensor
    guard: torch.Tensor
    positions: torch.Tensor


def effective(logits, labels, method, positions=None, *, guard=True):
    """Unweighted components and their fixed weighted sum. Positions index slots, not row IDs."""
    if (not logits.is_floating_point() or logits.ndim != 1 or labels.shape != logits.shape
            or labels.is_complex() or not torch.isfinite(logits).all() or type(guard) is not bool):
        raise ValueError('Expected finite logit and aligned binary label vectors')
    if method not in ('D', 'hard', 'random', 'M') or (positions is not None) != (method in ('random', 'M')):
        raise ValueError('Only random and M take an explicit selection table')
    labels = labels.to(logits.device)
    real, fake = real_positions(labels)
    if positions is not None:
        if not isinstance(positions, torch.Tensor) or positions.dtype not in (torch.int64, torch.int32):
            raise ValueError('Expected integer slot tensor')
        positions = positions.to(device=logits.device, dtype=torch.long)
        if (positions.shape != (count(real),) or positions.unique().numel() != len(positions)
                or (positions < 0).any() or (positions >= len(logits)).any() or (labels[positions] != 0).any()):
            raise ValueError('Invalid selection cardinality, repeated, out-of-batch or non-real slot')
    bce = functional.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
    if method == 'D':
        rank, positions = logits.new_zeros(()), real[:0]
    else:
        rank, positions = ranking(logits, real, fake, positions)
    penalty = logits[real].relu().square().mean() if guard else logits.new_zeros(())
    total = bce + WEIGHT * rank + GUARD_WEIGHT * penalty
    if not torch.isfinite(total):
        raise ValueError('Nonfinite effective loss')
    return Terms(total, bce, rank, penalty, positions)


def logit_vjp(probe, labels, method, positions=None, *, guard=True):
    """Compute one gradient vector for the entire batch, before splitting into microbatches."""
    with torch.enable_grad():
        values = probe.detach().requires_grad_(True)
        terms = effective(values, labels, method, positions, guard=guard)
        gradient, = torch.autograd.grad(terms.total, values)
    if not torch.isfinite(gradient).all():
        raise ValueError('Nonfinite logit gradient')
    return Terms(*(value.detach() for value in terms)), gradient


def backward(model, forward, clips, labels, method, random=None, *, guard=True):
    """B9 callback convention. Pass M's two original positions in the table argument as for random.

    Accumulates gradients only, never updates parameters. The caller owns zeroing and clipping.
    Discard gradients on a replay error. Both passes use the original order, including a short tail.
    """
    if len(clips) != len(labels) or not len(clips):
        raise ValueError('Batch length mismatch')
    stream = rng_state(clips.device)
    chunks = clips.split(MICRO)
    with torch.no_grad():
        buffers = [(buffer, buffer.clone()) for buffer in model.buffers()]
        try:
            probe = torch.cat([forward(batch) for batch in chunks])
        finally:
            for buffer, saved in buffers:
                buffer.copy_(saved)
            set_rng(stream, clips.device)
    terms, gradient = logit_vjp(probe, labels, method, random, guard=guard)
    for batch, expected, derivative in zip(chunks, probe.split(MICRO), gradient.split(MICRO), strict=True):
        logits = forward(batch)
        if not torch.equal(logits.detach(), expected):
            raise ValueError('Microbatch replay differs from the full-batch probe')
        logits.backward(derivative)
    return terms._replace(positions=terms.positions.cpu())


def b9_backward(model, forward, clips, labels, method, random=None, weight=WEIGHT, *, guard=False):
    """Drop-in B9 three-value API; first term includes the weighted guard only if explicitly enabled."""
    if weight != WEIGHT:
        raise ValueError('Ranking coefficient is frozen; use D for BCE without ranking')
    terms = backward(model, forward, clips, labels, method, random, guard=guard)
    return terms.bce + GUARD_WEIGHT * terms.guard, terms.rank, terms.positions
