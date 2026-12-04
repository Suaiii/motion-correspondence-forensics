"""Build a balanced GenVideo development split after integrity and cadence checks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

from acquire import ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "snn_mast_baseline_genvideo_3fps"))


def rows(path):
    with path.open() as handle:
        for line in handle:
            if line.endswith("\n"):
                yield json.loads(line)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(row):
    from features import decode

    path = Path(row["path"])
    try:
        if path.stat().st_size != row["size"] or digest(path) != row["sha256"]:
            raise ValueError("media integrity mismatch")
        _, timestamps = decode(path, match_three_fps=True, timestamps_only=True)
        if tuple(timestamps.index(x) for x in timestamps) != (0, 0, 2, 2, 2, 5, 5, 7):
            raise ValueError("unexpected repeated-frame positions")
    except (OSError, ValueError, IndexError) as exc:
        return str(exc)
    return None


def kinetics(receipts):
    with (ROOT / "upstream/k400_train_annotations.csv").open() as handle:
        official = {(row["youtube_id"], int(row["time_start"]), int(row["time_end"]))
                    for row in csv.DictReader(handle) if row["split"] == "train"}
    files = [receipts / "kinetics400.jsonl", *sorted(receipts.glob("k400_prefix_*/*.jsonl"))]
    for path in files:
        for row in rows(path):
            video, start, end = Path(row["path"]).stem.rsplit("_", 2)
            if (video, int(start), int(end)) in official:
                yield row


def select(candidates, calibration_ids, rejected):
    train, evaluation = {0: [], 1: []}, []
    seen_ids, seen_hashes = set(), set()
    for row in candidates:
        group = row["group"]
        ancestor = row["ancestor_id"]
        checksum = row["sha256"]
        if ancestor in seen_ids or checksum in seen_hashes:
            rejected.write(json.dumps(dict(sample_id=ancestor, group=group, reason="duplicate ancestor or hash")) + "\n")
            continue
        seen_ids.add(ancestor)
        seen_hashes.add(checksum)
        train_group = group in {"kinetics400", "pika"}
        label = int(group not in {"kinetics400", "msrvtt"})
        split = "train" if train_group else "calibration" if ancestor in calibration_ids else "development_test"
        entry = dict(sample_id=ancestor, ancestor_id=ancestor, split=split, path=row["path"],
                     label=label, condition="original", expected_sha256=checksum,
                     real_source=None if label else group, generator=group if label else None,
                     dataset_member=row["member"], upstream=row["source"], sampling_policy="matched_3fps")
        (train[label] if train_group else evaluation).append(entry)
    per_label = min(10000, *map(len, train.values()))
    if not per_label:
        raise ValueError(f"missing training class: {list(map(len, train.values()))}")
    return [*train[0][:per_label], *train[1][:per_label], *evaluation], {
        "available_kinetics": len(train[0]), "available_pika": len(train[1]), "train_per_label": per_label,
    }


def audit_results(candidates, output):
    cache_path = output / "audit_cache.jsonl"
    cached = {}
    if cache_path.exists():
        with cache_path.open() as handle:
            for line in handle:
                if line.endswith("\n"):
                    row = json.loads(line)
                    cached[row["path"], row["sha256"]] = row["reason"]
    pending = [row for row in candidates if (row["path"], row["sha256"]) not in cached]
    print(f"audit cached {len(candidates) - len(pending)}, pending {len(pending)}", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool, cache_path.open("a", buffering=1) as cache:
        for index, (row, reason) in enumerate(zip(pending, pool.map(audit, pending, chunksize=16)), 1):
            cached[row["path"], row["sha256"]] = reason
            cache.write(json.dumps(dict(path=row["path"], sha256=row["sha256"], reason=reason)) + "\n")
            if index % 1000 == 0 or index == len(pending):
                print(f"checked {index}/{len(pending)}", flush=True)
    return [cached[row["path"], row["sha256"]] for row in candidates]


def main():
    receipts = ROOT / "receipts"
    output = ROOT / "development_full"
    output.mkdir(exist_ok=True)
    if sys.argv[1:] in (["--audit-pika"], ["--audit-kinetics"], ["--audit-val"]):
        group = sys.argv[1].removeprefix("--audit-")
        source = kinetics(receipts) if group == "kinetics" else rows(
            receipts / ("pika.jsonl" if group == "pika" else "val_full.jsonl")
        )
        selected = list(source)
        reasons = audit_results(selected, output)
        print(dict(group=group, checked=len(selected), rejected=sum(reason is not None for reason in reasons)), flush=True)
        return
    calibration_ids = {row["ancestor_id"] for row in rows(ROOT / "development_v2/manifest.jsonl")
                       if row["split"] == "calibration"}
    candidates = list(kinetics(receipts))
    training_real_candidates = len(candidates)
    candidates.extend(rows(receipts / "pika.jsonl"))
    candidates.extend(rows(receipts / "val_full.jsonl"))
    candidates.sort(key=lambda row: (
        row["ancestor_id"] not in calibration_ids,
        hashlib.sha256(("genvideo-full-20261201:" + row["ancestor_id"]).encode()).digest(),
    ))
    accepted = []
    excluded = Counter()
    results = audit_results(candidates, output)
    with (output / "rejections.jsonl").open("w") as rejected:
        for row, reason in zip(candidates, results):
            if reason:
                excluded[row["group"]] += 1
                rejected.write(json.dumps(dict(sample_id=row["ancestor_id"], group=row["group"], reason=reason)) + "\n")
            else:
                accepted.append(row)
        kept, train = select(accepted, calibration_ids, rejected)
    counts = Counter(f'{row["split"]}/{row["generator"] or row["real_source"]}' for row in kept)
    generator_counts = [count for name, count in counts.items()
                        if name.startswith("development_test/") and name != "development_test/msrvtt"]
    if counts["calibration/msrvtt"] != len(calibration_ids) or len(generator_counts) != 10:
        raise ValueError(f"lost calibration IDs or generator coverage: {dict(counts)}")
    from run import audit_rows

    audit_rows(kept)
    manifest = output / f"manifest_matched_3fps_{train['train_per_label']}_per_label.jsonl"
    partial = manifest.with_suffix(".jsonl.part")
    with partial.open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    partial.replace(manifest)
    receipt = dict(**train, checked=len(candidates), official_kinetics_candidates=training_real_candidates,
                   counts=dict(counts), excluded_decode_or_integrity=dict(excluded),
                   videos=len(kept), manifest_sha256=digest(manifest), calibration_from="development_v2",
                   duplicate_frames_per_video=4, scope="development; published sources, rebuilt training IDs")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
