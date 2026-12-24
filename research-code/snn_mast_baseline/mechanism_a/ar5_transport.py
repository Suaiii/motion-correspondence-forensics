"""Frozen integer-grid correspondence and its sole intervention in B4 D."""

import hashlib

import numpy as np
import torch

from model import Detector


SIDE = 14
PATCH = 16
CELLS = SIDE * SIDE
STEPS = 8
FIRST = 2
IDENTITY = np.arange(CELLS, dtype=np.uint8)
YX = np.column_stack(np.divmod(np.arange(CELLS), SIDE))


def match_pairs(gray, settings):
    """All costs use untouched grayscale samples on the exact B4 view."""
    frames = gray.reshape(STEPS, SIDE, PATCH, SIDE, PATCH)
    blocks = frames.transpose(0, 1, 3, 2, 4).reshape(STEPS, SIDE, SIDE, -1)
    prior, current = blocks[1:-1], blocks[2:]
    radius = settings["radius"]
    offsets = [(dy, dx) for dy in range(-radius, radius + 1)
               for dx in range(-radius, radius + 1)]
    count = len(offsets)
    cost = np.full((STEPS - FIRST, SIDE, SIDE, count), np.inf, dtype=np.float32)
    reverse = np.full_like(cost, np.inf)
    for k, (dy, dx) in enumerate(offsets):
        y = slice(max(0, -dy), min(SIDE, SIDE - dy))
        x = slice(max(0, -dx), min(SIDE, SIDE - dx))
        yy = slice(y.start + dy, y.stop + dy)
        xx = slice(x.start + dx, x.stop + dx)
        distance = np.abs(current[:, y, x] - prior[:, yy, xx]).mean(-1)
        cost[:, y, x, k] = distance
        reverse[:, yy, xx, count - 1 - k] = distance

    def decide(matrix, source, target):
        matrix = matrix.reshape(STEPS - FIRST, CELLS, count)
        winner = matrix.argmin(-1)
        first, second = np.moveaxis(np.partition(matrix, 1, axis=-1)[..., :2], -1, 0)
        coords = YX[None] + np.asarray(offsets)[winner]
        dest = coords[..., 0] * SIDE + coords[..., 1]
        texture = settings["texture_min_levels"] / 255
        source_sd = source.std(-1).reshape(STEPS - FIRST, CELLS)
        target_sd = target.std(-1).reshape(STEPS - FIRST, CELLS)
        good = ((source_sd >= texture) & (np.take_along_axis(target_sd, dest, 1) >= texture)
                & (first <= settings["max_mae_levels"] / 255)
                & ((second - first) >= settings["gap_min_levels"] / 255)
                & (first <= settings["ratio_max"] * second))
        return dest, good, first

    q, fwd_ok, residual = decide(cost, current, prior)
    back, rev_ok, _ = decide(reverse, prior, current)
    consistent = np.take_along_axis(back, q, axis=1) == IDENTITY
    valid = fwd_ok & np.take_along_axis(rev_ok, q, axis=1) & consistent
    fixed = np.broadcast_to(IDENTITY, q.shape)
    aligned = np.where(valid, q, fixed).astype(np.uint8)
    return aligned, valid, residual, fwd_ok & ~consistent


def sham_field(aligned, sample_id, salt):
    """Scramble directions at each moved cell with its exact squared length."""
    seed = hashlib.sha256(f"{salt}|{sample_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], "little"))
    sham = aligned.copy()
    for t, p in np.argwhere(aligned != IDENTITY):
        q = aligned[t, p]
        squared = np.square(YX[q] - YX[p]).sum()
        choices = np.flatnonzero((np.square(YX - YX[p]).sum(1) == squared)
                                 & np.any(YX != YX[q], axis=1)
                                 & (np.abs(YX - YX[p]).max(1) <= 2))
        if len(choices):
            sham[t, p] = rng.choice(choices)
    return sham


def fields(rgb, sample_id, settings):
    gray = np.einsum("tcyx,c->tyx", rgb, np.array([.299, .587, .114], np.float32))
    aligned, valid, residual, mismatch = match_pairs(gray, settings)
    sham = sham_field(aligned, sample_id, settings["sham_salt"])
    moved = aligned != IDENTITY
    delta = YX[aligned] - YX[None]
    length = np.sqrt(np.square(delta).sum(-1))
    static_mae = np.abs(gray[2:] - gray[1:-1]).reshape(6, SIDE, PATCH, SIDE, PATCH)
    static_mae = static_mae.mean(axis=(2, 4)).reshape(6, CELLS)
    stats = dict(
        raw_mae=float(np.abs(gray[1:] - gray[:-1]).mean()),
        raw_rgb_mae=float(np.abs(rgb[1:] - rgb[:-1]).mean()),
        mean_displacement=float(length.mean()),
        match_residual=float(residual[valid].mean()) if valid.any() else None,
        reliable=int(valid.sum()), moved=int(moved.sum()),
        sham_changed=int(np.count_nonzero(sham != aligned)),
        static_suspect=int(np.count_nonzero(moved & (static_mae <= 1 / 255))),
        cycle_mismatch=int(mismatch.sum()),
    )
    return dict(aligned=aligned, sham=sham, valid=valid), stats


class TransportDetector(Detector):
    """Call the original projection, backbone, and readout with a local field."""

    _history_positions = None

    def temporal_features(self, residual, diagnostics=False, *, block_rates=False, positions=None):
        self._history_positions = positions
        try:
            return super().temporal_features(residual, diagnostics, block_rates=block_rates)
        finally:
            self._history_positions = None

    def input_dynamics(self, projected):
        positions = self._history_positions
        if positions is None:
            return super().input_dynamics(projected)
        if not self.integrate or positions.shape != (len(projected), STEPS - FIRST, CELLS):
            raise ValueError("Invalid history field shape or integration arm")
        threshold = self.log_threshold.exp().clamp(0.05, 10)[None, :, None, None, None]
        tau = (2 * self.log_tau.exp()).clamp(1, 20)[None, :, None, None, None]
        potential = torch.zeros_like(projected[:, 0])
        outputs = []
        for t, step in enumerate(projected.unbind(1)):
            if t >= FIRST:
                index = positions[:, t - FIRST, None, None, :].expand_as(potential.flatten(-2))
                potential = potential.flatten(-2).gather(-1, index).reshape_as(potential)
            potential = step + (1 - tau.reciprocal()) * potential
            output = self.activate(potential / threshold)
            potential = potential - output * threshold
            outputs.append(output)
        return torch.stack(outputs, dim=1)
