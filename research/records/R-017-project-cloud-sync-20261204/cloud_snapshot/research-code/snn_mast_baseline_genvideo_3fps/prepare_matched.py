"""Audit a GenVideo manifest with an identical four-frame cadence in both labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from features import decode


def audit(row):
    try:
        _, timestamps = decode(row["path"], match_three_fps=True, timestamps_only=True)
    except (OSError, ValueError, IndexError) as exc:
        return dict(row, reason=str(exc))
    pattern = tuple(timestamps.index(timestamp) for timestamp in timestamps)
    if pattern != (0, 0, 2, 2, 2, 5, 5, 7):
        raise ValueError(f"nonmatching duplicate positions: {row['path']}")
    return dict(row, sampling_policy="matched_3fps")


def main(source):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        audited = list(pool.map(audit, rows, chunksize=8))
    accepted = [row for row in audited if "reason" not in row]
    train_counts = Counter(row["label"] for row in accepted if row["split"] == "train")
    train_per_label = min(train_counts.values())
    kept_counts = Counter()
    for row in accepted:
        if row["split"] == "train":
            kept_counts[row["label"]] += 1
            if kept_counts[row["label"]] > train_per_label:
                row["reason"] = "balance training after cadence audit"
    accepted = [row for row in accepted if "reason" not in row]
    counts = Counter(f'{row["split"]}/{row["generator"] or row["real_source"]}' for row in accepted)
    expected_groups = {f'{row["split"]}/{row["generator"] or row["real_source"]}' for row in rows}
    if set(counts) != expected_groups or any(count < 25 for count in counts.values()):
        raise ValueError(f"insufficient matched coverage: {dict(counts)}")
    folder = source.parent
    manifest = folder / "manifest_matched_3fps.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in accepted)
    manifest.with_suffix(".tmp").write_text(payload)
    manifest.with_suffix(".tmp").replace(manifest)
    with (folder / "matched_3fps_rejections.jsonl").open("w") as handle:
        for row in audited:
            if "reason" in row:
                handle.write(json.dumps(dict(sample_id=row["sample_id"], reason=row["reason"])) + "\n")
    receipt = dict(source_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                   counts=dict(counts), videos=len(accepted), excluded=len(rows) - len(accepted),
                   repeated_source_frames_per_video=4, repeated_count_auroc=0.5,
                   source_offsets_seconds=["0", "0", "1/3", "1/3", "1/3", "2/3", "2/3", "1"])
    (folder / "matched_3fps_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
