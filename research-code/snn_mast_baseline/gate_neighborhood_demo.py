"""Algebraic readout check on synthetic gate maps. No video or detector scores."""
import json
import numpy as np


def neighborhood(gates, center=True):
    """One 3x3 excess-activity coincidence scalar per clip. Input [...,8,14,14]."""
    g = np.asarray(gates, dtype=np.float64)
    if g.shape[-3:] != (8, 14, 14) or not np.isfinite(g).all() or g.min() < 0 or g.max() > 1:
        raise ValueError('Expected finite sigmoid gate maps in [0, 1]')
    if center:
        g = np.maximum(g - g.mean(axis=(-2, -1), keepdims=True), 0)
    total = g.sum(axis=(-2, -1), keepdims=True)
    q = np.divide(g, total, out=np.zeros_like(g), where=total > 1e-12)
    prev = np.pad(q[..., :-1, :, :], [(0, 0)] * (q.ndim - 2) + [(1, 1), (1, 1)])
    local_mass = sum(prev[..., j:j+14, i:i+14] for j in range(3) for i in range(3))
    return (q[..., 1:, :, :] * local_mass).sum(axis=(-2, -1)).mean(axis=-1)


def main():
    paths = np.array([range(3, 11), [3, 7, 4, 8, 5, 9, 6, 10], range(10, 2, -1), [6] * 8])
    event = np.full((4, 8, 14, 14), .125)
    event[np.arange(4)[:, None], np.arange(8), 6, paths] += .5
    flat = event.reshape(4, 8, 196)
    stats = np.stack((flat.mean(-1), flat.max(-1), flat.std(-1)), -1)
    scalar = neighborhood(event)
    offset = np.arange(8)[None, :, None, None] / 32
    assert np.max(np.abs(stats - stats[:1])) < 1e-14
    assert np.allclose(scalar, [1, 0, 1, 1], atol=1e-14, rtol=0)
    assert np.array_equal(neighborhood(event + offset), scalar)
    flash = np.broadcast_to(.125 + offset, event[:1].shape)
    assert float(neighborhood(flash)[0]) == 0
    result = dict(description='Synthetic operator checks only. Not a detection experiment.',
                  max_abs_difference_in_O_input=float(np.max(np.abs(stats - stats[:1]))),
                  mean_max_population_std=stats[0, 0].tolist(),
                  neighborhood=dict(zip(['adjacent', 'reordered_same_positions', 'reversed', 'stationary'], scalar.tolist())),
                  uniform_flash=float(neighborhood(flash)[0]),
                  max_abs_change_with_unclipped_uniform_offsets=float(np.max(np.abs(neighborhood(event+offset) - scalar))))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
