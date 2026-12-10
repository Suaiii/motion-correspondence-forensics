"""Compare existing calibration candidate fingerprints to N3 and AIG development media."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from audit_calibration_near_duplicates import fingerprint
from audit_native_windows import file_hash, read_jsonl


def reference_rows(n3, aig_receipt):
    for row in read_jsonl(n3):
        if row["condition"] == "original":
            yield dict(source_id=f"N3/{row['sample_id']}", pool=f"N3/{row['split']}",
                       path=row["path"], sha256=row["expected_sha256"])
    for row in json.loads(aig_receipt.read_text())["files"]:
        yield dict(source_id=f"AIG/{row['local_path']}", pool="AIG/development_receipt",
                   path=str(aig_receipt.parent / row["local_path"]), sha256=row["sha256"])


def historical_rows(manifest):
    for row in read_jsonl(manifest):
        if row["variant"] == "clean":
            yield dict(source_id=f"v1/{row['relative_path']}", pool=f"v1/{row['package']}",
                       path=str(manifest.parent / row["relative_path"]), sha256=row["sha256"])


def matching_counts(candidate_hashes, reference_hashes):
    best = np.zeros(len(candidate_hashes), dtype=np.uint8)
    for shift in (-1, 0, 1):
        start = max(shift, 0)
        reference_start = max(-shift, 0)
        count = 5 - abs(shift)
        differences = candidate_hashes[:, start:start + count] ^ reference_hashes[
            reference_start:reference_start + count
        ]
        best = np.maximum(best, (np.bitwise_count(differences) <= 6).sum(axis=1))
    return best


def audit(fingerprints_path, refs, reference_inputs, output, workers):
    candidates = json.loads(fingerprints_path.read_text())
    valid = [row for row in candidates if "hashes" in row]
    if not valid or len({row["source_id"] for row in candidates}) != len(candidates):
        raise ValueError("expected nonempty candidate fingerprints with distinct IDs")
    candidate_hashes = np.asarray([row["hashes"] for row in valid], dtype=np.uint64)
    if candidate_hashes.shape != (len(valid), 5):
        raise ValueError("expected five hashes per candidate")
    refs = list(refs)
    if len({row["source_id"] for row in refs}) != len(refs):
        raise ValueError("reference media IDs must be distinct")
    totals = Counter(row["pool"] for row in refs)
    decoded, flagged = Counter(), Counter()
    errors = []
    cv2.setNumThreads(1)
    output.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool, \
            (output / "matches.jsonl").open("x") as matches:
        for i, (ref, evidence) in enumerate(zip(refs, pool.map(fingerprint, refs, chunksize=8)), 1):
            if "error" in evidence:
                errors.append(dict(reference=ref["source_id"], pool=ref["pool"], error=evidence["error"]))
            else:
                decoded[ref["pool"]] += 1
                counts = matching_counts(candidate_hashes, np.asarray(evidence["hashes"], dtype=np.uint64))
                for index in np.flatnonzero(counts >= 3):
                    flagged[ref["pool"]] += 1
                    print(json.dumps(dict(candidate=valid[index]["source_id"], reference=ref["source_id"],
                                          matched_frames=int(counts[index]))), file=matches)
            if i % 1000 == 0:
                print(f"processed {i}/{len(refs)} reference clips", flush=True)
    result = dict(candidate_clips=len(candidates), decoded_candidates=len(valid),
                  references=totals, decoded_references={k: decoded[k] for k in totals},
                  compared_pairs={k: decoded[k] * len(valid) for k in totals},
                  flagged_pairs={k: flagged[k] for k in totals},
                  failures_by_pool=Counter(row["pool"] for row in errors),
                  max_hamming_distance=6, minimum_matching_frames=3,
                  inputs_sha256={name: file_hash(path) for name, path in
                                 (("fingerprints", fingerprints_path), *reference_inputs)})
    (output / "failures.json").write_text(json.dumps(errors, indent=2) + "\n")
    with (output / "summary.tmp").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    (output / "summary.tmp").rename(output / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fingerprints", type=Path)
    parser.add_argument("references", nargs="+", type=Path,
                        help="N3 manifest followed by AIG development receipt, or one v1 manifest")
    parser.add_argument("--historical", action="store_true", help="use clean clips in the v1 manifest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.historical:
        if len(args.references) != 1:
            parser.error("--historical requires one v1 manifest")
        manifest, = args.references
        refs = historical_rows(manifest)
        inputs = (("historical", manifest),)
    else:
        if len(args.references) != 2:
            parser.error("expected the N3 manifest and the AIG development receipt")
        n3, aig_receipt = args.references
        refs = reference_rows(n3, aig_receipt)
        inputs = (("n3", n3), ("aig_receipt", aig_receipt))
    audit(args.fingerprints, refs, inputs, args.output, args.workers)
