"""Qualify the N2 source and normalized frames before paired feature extraction."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import torch

from audit_native_windows import audit, file_hash, read_jsonl
from cache_native_pairs import normalize
from run import audit_rows


def qualify(row):
    result = audit(row)
    if not result["eligible"]:
        return result
    try:
        frames = normalize(result)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result.update(eligible=False, reason=f"common normalization failed: {error}")
        return result
    digests = [sha256(frame.numpy().tobytes()).hexdigest() for frame in frames]
    repeat = result["sparse_repeat_map"]
    if len(set(digests)) != 8 or repeat != [0, 0, 2, 2, 4, 4, 6, 6]:
        raise ValueError("normalization did not preserve the dense/sparse contract")
    result.update(normalized_frame_sha256=digests, normalized_sparse_sha256=[digests[i] for i in repeat])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n2_manifest", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = read_jsonl(args.n2_manifest)
    audit_rows(rows)
    assets = json.loads(args.receipt.read_text())["files"]
    by_key = {(row["sha256"], row["split_group_id"]): row for row in assets}
    root = args.receipt.parent.resolve()
    candidates = []
    for row in rows:
        key = row["original_sha256"], row["ancestor_id"]
        asset = by_key[key]
        original = (root / asset["local_path"]).resolve(strict=True)
        if not original.is_relative_to(root):
            raise ValueError("asset outside receipt data root")
        candidates.append(dict(row, path=str(original), expected_sha256=key[0]))
    args.output.mkdir(parents=True, exist_ok=False)
    comparisons = defaultdict(Counter)
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with (args.output / "windows.jsonl").open("x") as handle:
            for result in pool.map(qualify, candidates):
                handle.write(json.dumps(result) + "\n")
                generator = result["generator"] or result["real_source"]
                key = f'{result["split"]}/{generator}'
                comparisons[key]["eligible" if result["eligible"] else "ineligible"] += 1
                groups[result["split"], result["ancestor_id"]].append(result["eligible"])
    complete = Counter()
    incomplete = Counter()
    for (split, _), flags in groups.items():
        (complete if all(flags) else incomplete)[split] += 1
    summary = dict(examined=len(candidates), by_split_source=comparisons,
                   complete_ancestors=complete, incomplete_ancestors=incomplete,
                   n2_manifest_sha256=file_hash(args.n2_manifest), receipt_sha256=file_hash(args.receipt),
                   per_clip_evidence_sha256=file_hash(args.output / "windows.jsonl"))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
