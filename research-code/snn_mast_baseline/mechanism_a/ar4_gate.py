"""Frozen B4 gate-map readout operators for the preregistered A-R4 diagnostic."""

import numpy as np

FRAME_ORDER_T = np.asarray((0, 4, 1, 5, 2, 6, 3, 7), dtype=np.int64)


def _maps(gates):
    value = np.asarray(gates, dtype=np.float64)
    if value.ndim == 3 and value.shape[-2:] == (8, 196):
        value = value.reshape(*value.shape[:-1], 14, 14)
    if value.ndim != 4 or value.shape[1:] != (8, 14, 14):
        raise ValueError("Expected gate maps with shape [N,8,196] or [N,8,14,14]")
    if not np.isfinite(value).all() or value.min(initial=0.0) < 0 or value.max(initial=1.0) > 1:
        raise ValueError("Gate responses must be finite and in [0,1]")
    return value


def _quality(gates, center=True):
    value = _maps(gates)
    if center:
        value = np.maximum(value - value.mean(axis=(-2, -1), keepdims=True), 0.0)
    mass = value.sum(axis=(-2, -1), keepdims=True)
    return np.divide(value, mass, out=np.zeros_like(value), where=mass > 1e-12)


def _neighborhood_from_quality(quality, previous_shift=0):
    previous = quality[:, :-1]
    if previous_shift:
        previous = np.roll(previous, shift=previous_shift, axis=-1)
    padded = np.pad(previous, ((0, 0), (0, 0), (1, 1), (1, 1)))
    height, width = quality.shape[-2:]
    local_mass = np.zeros_like(previous)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            local_mass += padded[
                :, :,
                1 + dy:1 + dy + height,
                1 + dx:1 + dx + width,
            ]
    pair_scores = (quality[:, 1:] * local_mass).sum(axis=(-2, -1))
    return pair_scores.mean(axis=1)


def variants(gates):
    """Return fixed N/S/T/U/I values, all using the same input gate maps."""
    maps = _maps(gates)
    centered = _quality(maps, center=True)
    uncentered = _quality(maps, center=False)
    same_cell = (centered[:, 1:] * centered[:, :-1]).sum(axis=(-2, -1)).mean(axis=1)
    return {
        "N": _neighborhood_from_quality(centered),
        "S": _neighborhood_from_quality(centered, previous_shift=7),
        "T": _neighborhood_from_quality(centered[:, FRAME_ORDER_T]),
        "U": _neighborhood_from_quality(uncentered),
        "I": same_cell,
    }


def explicit_neighborhood(gates, *, center=True, previous_shift=0):
    """Slow, direct-position implementation used as an independent audit."""
    maps = _maps(gates)
    rows = []
    for clip in maps:
        frame_quality = []
        for frame in clip:
            excess = np.maximum(frame - frame.mean(), 0.0) if center else frame.copy()
            total = float(excess.sum())
            frame_quality.append(excess / total if total > 1e-12 else np.zeros_like(excess))
        pair_scores = []
        for t in range(1, 8):
            previous = frame_quality[t - 1]
            if previous_shift:
                previous = np.roll(previous, shift=previous_shift, axis=1)
            total = 0.0
            for y in range(14):
                for x in range(14):
                    current_mass = frame_quality[t][y, x]
                    local = 0.0
                    for py in range(max(0, y - 1), min(14, y + 2)):
                        for px in range(max(0, x - 1), min(14, x + 2)):
                            local += previous[py, px]
                    total += current_mass * local
            pair_scores.append(total)
        rows.append(float(np.mean(pair_scores)))
    return np.asarray(rows, dtype=np.float64)
