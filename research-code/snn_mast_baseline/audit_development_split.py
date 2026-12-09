"""Audit exact development-split overlap and the original-media receipt join."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from audit_native_windows import file_hash, read_jsonl


def audit(n2_path, n3_path, receipt_path):
    n2, n3 = read_jsonl(n2_path), read_jsonl(n3_path)
    files = json.loads(receipt_path.read_text())["files"]
    receipt_ancestors = defaultdict(set)
    for row in files:
        receipt_ancestors[row["sha256"]].add(row["split_group_id"])
    ancestors = defaultdict(set)
    counts = defaultdict(Counter)
    for row in n2:
        ancestor, source_hash = row["ancestor_id"], row["original_sha256"]
        if receipt_ancestors[source_hash] != {ancestor}:
            raise ValueError("N2 source hash missing or has ambiguous ancestor in the receipt")
        split = row["split"]
        ancestors[split].add(ancestor)
        counts[split][row["generator"] or row["real_source"]] += 1
    crossed = {f"{a}:{b}": len(ancestors[a] & ancestors[b])
               for a, b in combinations(sorted(ancestors), 2)}
    if any(crossed.values()):
        raise ValueError("N2 ancestor crosses splits")
    return {
        "input_hashes": {key: file_hash(path) for key, path in
                         (("n2", n2_path), ("n3", n3_path), ("receipt", receipt_path))},
        "rows_by_split_and_source": counts,
        "ancestors_by_split": {split: len(ids) for split, ids in ancestors.items()},
        "n2_ancestor_overlap_between_splits": crossed,
        "n2_n3_exact_ancestor_overlap": len(set.union(*ancestors.values()) &
                                            {row["ancestor_id"] for row in n3}),
        "n2_n3_exact_original_hash_overlap": len({row["original_sha256"] for row in n2} &
                                                 {row["expected_sha256"] for row in n3}),
        "n2_receipt_joined_rows": len(n2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n2", type=Path)
    parser.add_argument("n3", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.n2, args.n3, args.receipt), indent=2))


if __name__ == "__main__":
    main()
