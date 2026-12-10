"""Measure spatial similarity of frames in flagged calibration pairs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from audit_native_windows import file_hash, read_jsonl


def sampled_frames(row):
    path = Path(row["path"])
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"media hash mismatch for {row['source_id']}")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 19:
            raise ValueError("insufficient frames for review")
        frames = []
        for fraction in np.linspace(.05, .95, 19):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int((frame_count - 1) * fraction))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"frame decode failed for {row['source_id']}")
            frames.append(cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA))
        return np.asarray(frames, dtype=np.float32) / 255
    finally:
        capture.release()


def review(candidates, matches):
    rows = {row["source_id"]: row for row in read_jsonl(candidates)}
    reviewed = []
    for pair in json.loads(matches.read_text()):
        left, right = (sampled_frames(rows[pair[key]]) for key in ("left", "right"))
        errors = np.abs(left[:, None] - right[None, :]).mean(axis=(2, 3, 4))
        reviewed.append(dict(
            fingerprint_matched_frames=pair["matched_frames"],
            aligned_median_absolute_pixel_error=float(np.median(errors.diagonal())),
            closest_frame_median_absolute_pixel_error=[
                float(np.median(errors.min(axis=axis))) for axis in (1, 0)
            ],
        ))
    return dict(candidates_sha256=file_hash(candidates), matches_sha256=file_hash(matches),
                pairs_reviewed=len(reviewed), samples_per_clip=19, pairs=reviewed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("matches", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(review(args.candidates, args.matches), indent=2, allow_nan=False))
