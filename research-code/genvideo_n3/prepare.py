"""Verify decoded PTS, media integrity and disjoint GenVideo cohort IDs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1] / "snn_mast_baseline"
sys.path.insert(0, str(BASE))


def rank(row):
    return hashlib.sha256(("genvideo-n3-20261201:" + row["ancestor_id"]).encode()).digest()


def check(record):
    from features import decode
    import torch

    torch.set_num_threads(1)
    path = Path(record["path"])
    try:
        if path.stat().st_size != record["size"]:
            raise ValueError("size mismatch")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
                raise ValueError("SHA-256 mismatch")
        _, pts = decode(path, allow_repeat=True)
        return dict(record, pts_seconds=pts)
    except Exception as exc:
        return dict(record, error=f"{type(exc).__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-per-label", type=int, default=2000)
    parser.add_argument("--real-calibration", type=int, default=100)
    parser.add_argument("--kinetics-shards", nargs="+", type=Path)
    parser.add_argument("--max-pika-qc", type=int, default=3000)
    args = parser.parse_args()
    inputs = []
    receipt_root = args.data / "receipts"
    kinetic = args.kinetics_shards or [receipt_root / "kinetics400.jsonl"]
    sources = [*kinetic, receipt_root / "pika.jsonl", receipt_root / "val.jsonl"]
    for source in sources:
        rows = []
        for line in source.read_text().splitlines(keepends=True):
            if line.endswith("\n") and line.strip():
                rows.append(json.loads(line))
        if source.name == "pika.jsonl":
            rows = sorted(rows, key=rank)[:args.max_pika_qc]
        inputs.extend(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    groups, seen_hash, rejected = defaultdict(list), {}, []
    with ProcessPoolExecutor(max_workers=4) as pool, (args.output / "qc.jsonl").open("w") as qc:
        for i, rec in enumerate(pool.map(check, inputs, chunksize=8), 1):
            qc.write(json.dumps(rec) + "\n")
            if "error" in rec:
                rejected.append(rec["path"])
            elif rec["sha256"] in seen_hash:
                if rec["group"] != seen_hash[rec["sha256"]]:
                    raise ValueError(f"duplicate file across cohorts: {rec['path']}")
            else:
                seen_hash[rec["sha256"]] = rec["group"]
                groups[rec["group"]].append(rec)
            if i % 250 == 0:
                print(f"QC {i}/{len(inputs)}", flush=True)
    for rows in groups.values():
        rows.sort(key=rank)
    train_count = min(args.train_per_label, len(groups["kinetics400"]), len(groups["pika"]))
    real_count = len(groups["msrvtt"])
    if train_count < 50 or real_count < args.real_calibration + 25 or len(groups) != 13:
        raise ValueError(f"insufficient verified data: {dict((k, len(v)) for k, v in groups.items())}")
    seen_ancestor = set()
    repeated = Counter()
    counts = Counter()
    with (args.output / "manifest.jsonl").open("w") as output:
        for group, rows in sorted(groups.items()):
            real = group in ("kinetics400", "msrvtt")
            if group in ("kinetics400", "pika"):
                rows = rows[:train_count]
            for i, row in enumerate(rows):
                split = ("train" if group in ("pika", "kinetics400") else "calibration"
                         if group == "msrvtt" and i < args.real_calibration else "development_test")
                ancestor = row["ancestor_id"]
                if ancestor in seen_ancestor:
                    raise ValueError(f"duplicate ancestor: {ancestor}")
                seen_ancestor.add(ancestor)
                counts[f"{split}/{group}"] += 1
                if len(set(row["pts_seconds"])) < 8:
                    repeated[f"{split}/{group}"] += 1
                record = dict(sample_id=ancestor, ancestor_id=ancestor, split=split, path=row["path"],
                              label=int(not real), condition="original", expected_sha256=row["sha256"],
                              real_source=group if real else None, generator=None if real else group,
                              dataset_member=row["member"], upstream=row["source"],
                              sampling_policy="nearest_repeat")
                output.write(json.dumps(record) + "\n")
    receipt = dict(inputs=len(inputs), rejected_decode_or_integrity=len(rejected),
                   duplicate_assets=len(inputs) - len(rejected) - sum(map(len, groups.values())),
                   counts=counts, clips_with_repeated_frames=repeated, manifest_sha256=hashlib.sha256(
                       (args.output / "manifest.jsonl").read_bytes()).hexdigest(),
                   scope="GenVideo-source development subset; MAST training clip IDs unavailable")
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
