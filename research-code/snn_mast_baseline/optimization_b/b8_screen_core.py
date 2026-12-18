"""Deterministic, model-score-blind B8 matching primitives."""

import hashlib
from fractions import Fraction

import numpy as np

POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
DCT_BASIS = np.cos(np.pi / 32 * (np.arange(32, dtype=np.float64)[None, :] + .5)
                   * np.arange(8, dtype=np.float64)[:, None])


def pack_little_bit_order(values):
    return int(np.packbits(np.asarray(values, dtype=np.uint8).ravel()).view("<u8")[0])


def dhash64(gray):
    from PIL import Image

    small = np.asarray(Image.fromarray(gray).resize((9, 8), Image.Resampling.LANCZOS))
    return pack_little_bit_order(small[:, :-1] > small[:, 1:])


def phash64(gray):
    from PIL import Image

    values = np.asarray(Image.fromarray(gray).resize((32, 32), Image.Resampling.LANCZOS),
                        dtype=np.float64)
    coeff = DCT_BASIS @ values @ DCT_BASIS.T
    flat = coeff.ravel()
    median = np.median(flat[1:])
    return pack_little_bit_order(flat > median)


def resized_rgb_160_96(frame_or_rgb):
    import av

    if isinstance(frame_or_rgb, av.VideoFrame):
        frame = frame_or_rgb
    else:
        frame = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(frame_or_rgb, dtype=np.uint8), format="rgb24"
        )
    return frame.reformat(width=160, height=96, format="rgb24").to_ndarray(format="rgb24")


def frame_hashes(frame_or_rgb):
    from PIL import Image

    resized = resized_rgb_160_96(frame_or_rgb)
    gray = np.asarray(Image.fromarray(resized).convert("L"))
    center = gray[10:86, 16:144]
    return np.asarray((dhash64(gray), phash64(gray), dhash64(center), phash64(center)),
                      dtype="<u8")


def hamming64(left, right):
    value = (int(left) ^ int(right))
    return int(POPCOUNT[np.frombuffer(value.to_bytes(8, "little"), dtype=np.uint8)].sum())


def first_window_hits(left_hashes, right_hashes, max_distance=8):
    left_hashes = np.asarray(left_hashes, dtype="<u8")
    right_hashes = np.asarray(right_hashes, dtype="<u8")
    if left_hashes.shape != (4, 4) or right_hashes.shape != (4, 4):
        raise ValueError("first-window signatures must be four distinct PTS by four hashes")
    best = 0
    best_shift = None
    best_frames = []
    for shift in (-1, 0, 1):
        left_start, right_start = max(0, shift), max(0, -shift)
        length = 4 - abs(shift)
        matched = []
        for offset in range(length):
            distances = [hamming64(left_hashes[left_start + offset, channel],
                                   right_hashes[right_start + offset, channel])
                         for channel in range(4)]
            if min(distances) <= max_distance:
                matched.append((left_start + offset, right_start + offset,
                                int(np.argmin(distances)), min(distances)))
        if len(matched) > best:
            best, best_shift, best_frames = len(matched), shift, matched
    return {"hit_count": best, "shift": best_shift, "matched_frames": best_frames,
            "detected": best >= 3}


def first_window_hit_mask(left_hashes, right_hashes, max_distance=8, min_frames=3):
    left = np.asarray(left_hashes, dtype="<u8")
    right = np.asarray(right_hashes, dtype="<u8")
    if left.shape != (4, 4) or right.ndim != 3 or right.shape[1:] != (4, 4):
        raise ValueError("expected one [4,4] query and [N,4,4] targets")
    best = np.zeros(len(right), dtype=np.uint8)
    for shift in (-1, 0, 1):
        left_start, right_start = max(shift, 0), max(-shift, 0)
        length = 4 - abs(shift)
        xor = left[left_start:left_start + length][None, :, :] ^ \
            right[:, right_start:right_start + length, :]
        distances = POPCOUNT[
            xor.view(np.uint8).reshape(len(right), length, 4, 8)
        ].sum(axis=-1)
        hits = np.any(distances <= max_distance, axis=-1).sum(axis=-1).astype(np.uint8)
        best = np.maximum(best, hits)
    return best >= min_frames


def strict_increasing_triple(left_pts, right_pts, left_hashes, right_hashes, max_distance=8):
    left_pts = [value if isinstance(value, Fraction) else Fraction(str(value))
                for value in left_pts]
    right_pts = [value if isinstance(value, Fraction) else Fraction(str(value))
                 for value in right_pts]
    left_hashes = np.asarray(left_hashes, dtype="<u8")
    right_hashes = np.asarray(right_hashes, dtype="<u8")
    if len(left_pts) != len(left_hashes) or len(right_pts) != len(right_hashes):
        raise ValueError("PTS/hash lengths differ")
    if np.any(np.diff(left_pts) <= 0) or np.any(np.diff(right_pts) <= 0):
        raise ValueError("multi-time PTS must be unique and strictly increasing")
    candidates = []
    for left_index, left_time in enumerate(left_pts):
        for right_index, right_time in enumerate(right_pts):
            channels = [channel for channel in range(2)
                        if hamming64(left_hashes[left_index, channel],
                                     right_hashes[right_index, channel]) <= max_distance]
            if channels:
                candidates.append((left_index, right_index, left_time - right_time, channels))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    for first_index, (i0, j0, d0, c0) in enumerate(candidates):
        for middle_index in range(first_index + 1, len(candidates)):
            i1, j1, d1, c1 = candidates[middle_index]
            if i1 <= i0 or j1 <= j0:
                continue
            if left_pts[i1] - left_pts[i0] > Fraction(3, 2) \
                    or right_pts[j1] - right_pts[j0] > Fraction(3, 2):
                continue
            if abs(d1 - d0) > Fraction(1, 2):
                continue
            for i2, j2, d2, c2 in candidates[middle_index + 1:]:
                if i2 <= i1 or j2 <= j1:
                    continue
                if left_pts[i2] - left_pts[i0] > Fraction(3, 2) \
                        or right_pts[j2] - right_pts[j0] > Fraction(3, 2):
                    continue
                if max(d0, d1, d2) - min(d0, d1, d2) > Fraction(1, 2):
                    continue
                return {"detected": True, "witness": {
                    "left_indices": [i0, i1, i2], "right_indices": [j0, j1, j2],
                    "offsets": [str(d0), str(d1), str(d2)],
                    "channels": [c0, c1, c2],
                }}
    return {"detected": False, "witness": None}


def stable_topk(scores, k=50):
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError("expected one query score vector")
    rows = np.arange(len(scores), dtype=np.int64)
    return np.lexsort((rows, -scores))[:k]


def normalize_embeddings(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("embeddings must be a finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm embedding")
    return values / norms


def full_library_topk(query, library, row_ids, k=50):
    query = np.asarray(query, dtype=np.float32)
    library = np.asarray(library, dtype=np.float32)
    row_ids = np.asarray(row_ids, dtype=np.int64)
    if query.ndim != 1 or library.ndim != 2 or library.shape[1] != query.shape[0]:
        raise ValueError("query and library embedding dimensions differ")
    if len(row_ids) != len(library) or len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("library row IDs must be unique and aligned")
    if not np.isfinite(query).all() or not np.isfinite(library).all():
        raise ValueError("nonfinite retrieval embedding")
    scores = library @ query
    order = np.lexsort((row_ids, -scores))[:min(k, len(scores))]
    return [(int(row_ids[index]), float(scores[index])) for index in order]


def n3_production_batch_starts(selected_indices, batch_size=4):
    if batch_size < 1:
        raise ValueError("N3 cache batch size must be positive")
    return sorted({(int(index) // batch_size) * batch_size for index in selected_indices})


def deterministic_order(key, value):
    return hashlib.sha256(f"{key}{value}".encode()).digest()


def selftest():
    one = np.zeros(64, dtype=np.uint8)
    one[0] = 1
    if pack_little_bit_order(one) != (1 << 7):
        raise AssertionError("B1 little-endian byte/bit contract changed")
    base = np.asarray([0., .34, .68, 1.02, 1.36])
    rng = np.random.default_rng(4108)
    hashes = rng.integers(0, np.iinfo(np.uint64).max, size=(5, 2), dtype=np.uint64)
    shifted = base + .5
    positive = strict_increasing_triple(base, shifted, hashes, hashes)
    if not positive["detected"]:
        raise AssertionError("strict offset triple failed")
    edge_left = np.asarray([0.0, .75, 1.5])
    edge_right = np.asarray([0.0, .75, 1.0])
    edge_hash = hashes[:3]
    if not strict_increasing_triple(edge_left, edge_right, edge_hash, edge_hash)["detected"]:
        raise AssertionError("inclusive 1.5 second/0.5 second boundary failed")
    spread_left = np.asarray([0.0, .6, 1.2])
    spread_right = np.asarray([0.0, .1, .2])
    if strict_increasing_triple(spread_left, spread_right, edge_hash, edge_hash)["detected"]:
        raise AssertionError("offset range above 0.5 seconds accepted")
    duplicate_pts = base.copy()
    duplicate_pts[2] = duplicate_pts[1]
    try:
        strict_increasing_triple(duplicate_pts, shifted, hashes, hashes)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate PTS accepted")
    scrambled_hashes = hashes[::-1]
    scrambled = strict_increasing_triple(base, base, hashes, scrambled_hashes)
    if scrambled["detected"]:
        raise AssertionError("non-monotone spatial-time mapping accepted")
    zero = np.zeros((4, 4), dtype="<u8")
    positive_first = first_window_hits(zero, zero)
    if positive_first["hit_count"] != 4:
        raise AssertionError("first-window exact alignment failed")
    try:
        first_window_hits(np.zeros((5, 4), dtype="<u8"), np.zeros((5, 4), dtype="<u8"))
    except ValueError:
        pass
    else:
        raise AssertionError("fifth first-window sample was accepted")
    left_shift_plus = rng.integers(0, np.iinfo(np.uint64).max, size=(4, 4), dtype=np.uint64)
    right_shift_plus = rng.integers(0, np.iinfo(np.uint64).max, size=(4, 4), dtype=np.uint64)
    left_shift_plus[1:] = right_shift_plus[:3]
    if first_window_hits(left_shift_plus, right_shift_plus)["shift"] != 1:
        raise AssertionError("positive first-window offset was not found")
    left_shift_minus = rng.integers(0, np.iinfo(np.uint64).max, size=(4, 4), dtype=np.uint64)
    right_shift_minus = rng.integers(0, np.iinfo(np.uint64).max, size=(4, 4), dtype=np.uint64)
    left_shift_minus[:3] = right_shift_minus[1:]
    if first_window_hits(left_shift_minus, right_shift_minus)["shift"] != -1:
        raise AssertionError("negative first-window offset was not found")
    tied = stable_topk(np.asarray([.5, .5, .5, .1]), 3)
    if tied.tolist() != [0, 1, 2]:
        raise AssertionError("top-k tie order is not row-stable")
    library = np.asarray([[1., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
    retrieved = full_library_topk(np.asarray([1., 0.]), library, [7, 3, 9], 2)
    if [row for row, _ in retrieved] != [3, 7]:
        raise AssertionError("full-library retrieval tie order is not fixed-row stable")
    # Repeated source indices may never manufacture a strict three-frame witness.
    one_frame_pts = np.asarray([1.0])
    one_frame_hash = np.zeros((1, 2), dtype="<u8")
    if strict_increasing_triple(one_frame_pts, one_frame_pts, one_frame_hash, one_frame_hash)["detected"]:
        raise AssertionError("single instant counted multiple times")
    # A degenerate all-zero signature remains an explicit collision; the
    # screening layer must report it rather than tuning a threshold away.
    zeros = np.zeros((4, 4), dtype="<u8")
    if not first_window_hits(zeros, zeros)["detected"]:
        raise AssertionError("all-zero collision was not observable")
    return {"status": "passed", "checks": 13}


if __name__ == "__main__":
    print(selftest())
