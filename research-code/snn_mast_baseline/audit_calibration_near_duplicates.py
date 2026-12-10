"""Screen within the candidate pool for clips with similar sampled frames."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from audit_native_windows import file_hash, read_jsonl


def fingerprint(row):
    path = Path(row["path"])
    try:
        if file_hash(path) != row["sha256"]:
            raise ValueError("media hash differs from receipt")
        capture = cv2.VideoCapture(str(path))
        try:
            length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if length < 5:
                raise ValueError("insufficient decoded frame count")
            hashes = []
            for fraction in (.1, .3, .5, .7, .9):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int((length - 1) * fraction))
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("failed to decode sampled frame")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
                coeff = cv2.dct(small.astype(np.float32))[:8, :8].reshape(-1)
                hashes.append(int.from_bytes(np.packbits(coeff > np.median(coeff[1:])), "big"))
        finally:
            capture.release()
        return dict(source_id=row["source_id"], hashes=hashes)
    except (OSError, ValueError, cv2.error) as error:
        return dict(source_id=row["source_id"], error=str(error))


def matched_frames(left, right, distance):
    return max(
        sum((a ^ b).bit_count() <= distance for a, b in zip(left[max(shift, 0):],
                                                            right[max(-shift, 0):]))
        for shift in (-1, 0, 1)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cv2.setNumThreads(1)
    rows = read_jsonl(args.candidates)
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("candidate IDs must be distinct")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fingerprints = list(pool.map(fingerprint, rows))
    valid = [row for row in fingerprints if "hashes" in row]
    flagged = []
    for left, right in combinations(valid, 2):
        count = matched_frames(left["hashes"], right["hashes"], 6)
        if count >= 3:
            flagged.append(dict(left=left["source_id"], right=right["source_id"], matched_frames=count))
    result = dict(candidate_sha256=file_hash(args.candidates), candidates=len(rows),
                  decoded=len(valid), compared_pairs=len(valid) * (len(valid) - 1) // 2,
                  max_hamming_distance=6, minimum_matching_frames=3, flagged_pairs=len(flagged),
                  failures=[row for row in fingerprints if "error" in row])
    args.output.mkdir()
    for name, value in (("summary", result), ("matches", flagged), ("fingerprints", fingerprints)):
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    main()
