"""Effective-batch real/fake ranking with bounded-memory microbatch replay."""
import hashlib
import math

import torch
from torch.nn import functional as F

WEIGHT = .25
MICRO = 8


def real_positions(labels):
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError('Expected BCE labels real=0, fake=1')
    real = (labels == 0).nonzero().flatten()
    fake = (labels == 1).nonzero().flatten()
    if not len(real) or not len(fake):
        raise ValueError('Effective batch must contain both roles')
    return real, fake


def count(real):
    return math.ceil(len(real) / 20)


def random_positions(labels, seed, direction, step):
    real, _ = real_positions(labels)
    token = f'b9-tail-v1|{seed}|{direction}|{step}'.encode()
    rng = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(token).digest()[:8], 'little'))
    return real[torch.randperm(len(real), generator=rng)[:count(real)]]


def ranking(logits, real, fake, selected=None):
    if selected is None:
        order = torch.argsort(logits.detach()[real], descending=True, stable=True)
        selected = real[order[:count(real)]]
    return F.softplus(logits[selected, None] - logits[None, fake]).mean(), selected


def rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None


def set_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def backward(model, forward, clips, labels, method, random=None, weight=WEIGHT):
    """Apply B4 BCE plus the full-batch rank gradient in original microbatch order."""
    batches = tuple(clips.split(MICRO))
    device = clips.device
    real, fake = (positions.to(device) for positions in real_positions(labels))
    labels = labels.to(device)
    stream = rng_state(device)
    with torch.no_grad():
        buffers = [(buf, buf.clone()) for buf in model.buffers()]
        probe = torch.cat([forward(x) for x in batches])
        for buf, saved in buffers:
            buf.copy_(saved)
    set_rng(stream, device)
    values = probe.detach().requires_grad_(True)
    if method not in ('hard', 'random') or (method == 'random') != (random is not None):
        raise ValueError('Unexpected ranking method or random table')
    rank_loss, selected = ranking(values, real, fake, random.to(device) if random is not None else None)
    gradient, = torch.autograd.grad(rank_loss, values)
    predictions, losses = [], []
    for x, y, grad in zip(batches, labels.split(MICRO), gradient.split(MICRO), strict=True):
        logits = forward(x)
        predictions.append(logits.detach())
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction='sum') / len(labels)
        if weight:
            torch.autograd.backward((bce, logits), (None, grad * weight))
        else:
            bce.backward()
        losses.append(bce.detach())
    if not torch.equal(torch.cat(predictions), probe):
        raise ValueError('Full-batch probe and gradient replay logits differ')
    return torch.stack(losses).sum(), rank_loss.detach(), selected.detach().cpu()
