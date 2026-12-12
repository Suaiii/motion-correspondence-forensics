"""Check paired feature caches against the independently qualified source cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from audit_native_windows import file_hash, read_jsonl


def verify(cache, qualification):
    report = json.loads((cache / "summary.json").read_text())
    cohort = json.loads((qualification / "summary.json").read_text())
    evidence = qualification / "windows.jsonl"
    if file_hash(evidence) != cohort["per_clip_evidence_sha256"]:
        raise ValueError("qualification evidence differs from its receipt")
    for key in ("n2_manifest_sha256", "receipt_sha256"):
        if report[key] != cohort[key]:
            raise ValueError(f"cache and qualification differ in {key}")
    packages = {}
    for mode in ("dense", "sparse"):
        path = cache / f"{mode}.pt"
        if file_hash(path) != report[f"{mode}_sha256"]:
            raise ValueError(f"{mode} cache differs from the extraction receipt")
        packages[mode] = torch.load(path, map_location="cpu", weights_only=True)
    rows = packages["dense"]["rows"]
    if rows != packages["sparse"]["rows"]:
        raise ValueError("dense and sparse cache identities differ")
    fields = ("sample_id", "ancestor_id", "label", "split", "expected_sha256",
              "generator", "real_source", "condition")
    expected = [tuple(row[field] for field in fields) for row in read_jsonl(evidence)
                if row["eligible"]]
    observed = [tuple(row[field] for field in fields) for row in rows]
    if observed != expected or len(set(observed)) != len(rows):
        raise ValueError("cache membership differs from the qualified cohort")
    for field, trailing_shape in (("residual", (8, 7, 14, 14)), ("video", (512,)),
                                  ("trajectory", (16,))):
        for mode, package in packages.items():
            value = package[field]
            if value.shape != (len(rows), *trailing_shape) or not torch.isfinite(value).all():
                raise ValueError(f"{mode} {field} has invalid shape or nonfinite values")
    # Pixel channels 0–3 are first-order differences. Channel 4 and the
    # trajectory channels have different temporal definitions.
    sparse = packages["sparse"]["residual"][:, (1, 3, 5, 7), :4]
    if torch.count_nonzero(sparse):
        raise ValueError("pixel first-order differences are nonzero at repeated steps")
    dense = packages["dense"]["residual"][:, (1, 3, 5, 7), :4]
    nonzero = dense.abs().sum(dim=(2, 3, 4)) > 0
    return dict(cache_hashes={k: report[f"{k}_sha256"] for k in packages},
                evidence_sha256=cohort["per_clip_evidence_sha256"],
                checkpoint_contract="X-CLIP cache: residual[8,7,14,14], video[512], trajectory[16]",
                paired_rows=len(rows), splits=Counter(row["split"] for row in rows),
                dense_nonzero_first_difference_by_step=nonzero.sum(dim=0).tolist(),
                sparse_nonzero_first_difference_by_step=[0] * sparse.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("qualification", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(verify(args.cache, args.qualification), indent=2))


if __name__ == "__main__":
    main()
