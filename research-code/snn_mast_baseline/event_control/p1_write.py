"""One local, budget-conserving competition at emission. No access to class, ID or future."""
import torch


def pools(x):
    return x.unflatten(-2, (7, 2)).unflatten(-1, (7, 2)).transpose(-3, -2).flatten(-2)


def unpack(x):
    return x.unflatten(-1, (2, 2)).transpose(-3, -2).flatten(-2).flatten(-3, -2)


def _redistribute(q, disagreement, integer):
    high, ix = disagreement.max(-1, keepdim=True)
    low, iy = disagreement.min(-1, keepdim=True)
    ix = ix.expand_as(q[..., :1])
    iy = iy.expand_as(q[..., :1])
    receiver, donor = q.gather(-1, ix), q.gather(-1, iy)
    span = high-low
    mass = torch.minimum(receiver, 16-receiver)
    mass = torch.minimum(mass, (donor-1).clamp_min(0))
    mass = torch.minimum(mass, span/(span+40))
    if integer:
        mass = (mass+.5).floor()
    y = q.scatter_add(-1, iy, -mass)
    return y.scatter_add_(-1, ix, mass)


def compete(proposals, offset, integer):
    """Input is the unmodified encoder's [0,16] proposals; return emitted strengths only."""
    if offset is None:
        return proposals
    if tuple(offset) not in ((0, 0), (6, 6)):
        raise ValueError("unsupported phase")
    groups = pools(proposals[:, 2:]).split((5, 2), dim=2)
    # 640 * centered group mean in [0,1] units. This common factor keeps all
    # discrete comparisons, especially h ties and span=1/16, exact in FP64.
    totals = [group.sum(2, keepdim=True) for group in groups]
    maps = [k * (4*t-t.sum(-1, keepdim=True)) for k,t in zip((2,5), totals)]
    out = []
    for c, q in enumerate(groups):
        partner = maps[1-c]
        if offset[0]:
            partner = partner.roll((offset[0]//2, offset[1]//2), (-3, -2))
        out.append(_redistribute(q, (maps[c]-partner).abs(), integer))
    return torch.cat([proposals[:, :2], unpack(torch.cat(out, dim=2))], dim=1)


def audit(q, y, integer):
    """Integrity checks cover training too. Return per-clip counts for separate reporting."""
    epsilon = 0 if integer else 1e-12
    if not torch.isfinite(y).all() or y.min() < 0 or y.max() > 16:
        raise ValueError("invalid emitted strength")
    if integer and not torch.equal(y, y.round()):
        raise ValueError("non-integer count")
    if torch.count_nonzero(q[:, 0]) or torch.count_nonzero(q[:, 1, [4, 6]]):
        raise ValueError("invalid padding")
    if not torch.equal(q[:, :2], y[:, :2]) or not torch.equal(q > 0, y > 0):
        raise ValueError("prefix or support changed")
    difference = pools(y[:, 2:] - q[:, 2:])
    if (difference.sum(-1).abs().max() > epsilon or
            difference.abs().sum(-1).max() > 2 + epsilon or
            (difference != 0).sum(-1).max() > 2):
        raise ValueError("pool budget or single-move rule")
    moved = (y-q).clamp_min(0)
    delta = y[:, 1:].diff(dim=1, prepend=torch.full_like(y[:, 1:2], 8.))
    delta[:, 0, [4, 6]] = 0
    delta[:, 1, [4, 6]] = y[:, 2, [4, 6]] - 8
    # Continuous quantities are analog magnitudes only; do not report as packets.
    return dict(units=y.sum((2, 3, 4)), nonzero=(y != 0).sum((2, 3, 4)),
                moved=moved.sum((2, 3, 4)), changed=(moved > 0).sum((2, 3, 4)),
                delta_units=delta.abs().sum((2, 3, 4)),
                delta_nonzero=(delta != 0).sum((2, 3, 4)))
