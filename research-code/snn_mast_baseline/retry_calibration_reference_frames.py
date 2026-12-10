"""Retry seek failures by fingerprinting the sequentially decoded video frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from audit_calibration_cross_pool import matching_counts, reference_rows
from audit_native_windows import file_hash


def sequential_hashes(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    hashes = []
    try:
        reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            coeff = cv2.dct(small.astype(np.float32))[:8, :8].reshape(-1)
            hashes.append(int.from_bytes(np.packbits(coeff > np.median(coeff[1:])), "big"))
    finally:
        capture.release()
    sample = [hashes[int((len(hashes) - 1) * fraction)] for fraction in (.1, .3, .5, .7, .9)] \
        if len(hashes) >= 5 else []
    return reported_count, len(hashes), sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fingerprints", "n3", "aig_receipt", "failures"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    references = {row["source_id"]: row for row in reference_rows(args.n3, args.aig_receipt)}
    candidates = [row for row in json.loads(args.fingerprints.read_text()) if "hashes" in row]
    candidate_hashes = np.asarray([row["hashes"] for row in candidates], dtype=np.uint64)
    outcomes = []
    for failure in json.loads(args.failures.read_text()):
        reference = references[failure["reference"]]
        path = Path(reference["path"])
        if file_hash(path) != reference["sha256"]:
            raise ValueError(f"media hash mismatch for {reference['source_id']}")
        reported, decoded, hashes = sequential_hashes(path)
        outcome = dict(pool=reference["pool"], media_sha256=reference["sha256"],
                       reported_frames=reported, decoded_frames=decoded,
                       compared_pairs=len(candidates) if hashes else 0, flagged=[])
        if hashes:
            counts = matching_counts(candidate_hashes, np.asarray(hashes, dtype=np.uint64))
            outcome["flagged"] = [
                dict(candidate=candidates[i]["source_id"], matched_frames=int(counts[i]))
                for i in np.flatnonzero(counts >= 3)
            ]
        outcomes.append(outcome)
    print(json.dumps(dict(fingerprints_sha256=file_hash(args.fingerprints),
                          failures_sha256=file_hash(args.failures), references=outcomes), indent=2))


if __name__ == "__main__":
    main()
