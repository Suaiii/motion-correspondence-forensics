"""Build the frozen 24-ancestor O/V development manifest from the R-016 receipt."""
import argparse
from itertools import product
import json
import hashlib
from pathlib import Path

CONDITIONS = {
    "original", "fps24_dupdrop", "fps30_dupdrop", "scale0.5", "scale0.75", "scale1.25",
    "x264_crf23_bf0", "x264_crf23_default", "x264_crf28_bf0", "x264_crf28_default",
    "x264_crf33_bf0", "x264_crf33_default", "x264_crf38_bf0", "x264_crf38_default",
    "x265_crf28_default",
}


def build(source):
    paired = []
    for line in source.read_text().splitlines():
        row = json.loads(line)
        if row["generator"] not in {"paired_O", "paired_V"}:
            continue
        if not row.get("source_video_id") or not row.get("anchor_id"):
            raise ValueError("paired source lacks reviewed ancestry")
        label = int(row["generator"] == "paired_V")
        paired.append(dict(sample_id=f'{row["anchor_id"]}:{label}', ancestor_id=row["source_video_id"],
                           label=label, condition=row["condition"], path=row["path"],
                           real_source="Vript" if label == 0 else None,
                           expected_sha256=row["sha256"]))
    ancestors = sorted({r["ancestor_id"] for r in paired},
                       key=lambda ancestor: hashlib.sha256(ancestor.encode()).hexdigest())
    keys = [(r["ancestor_id"], r["label"], r["condition"]) for r in paired]
    expected = set(product(ancestors, (0, 1), CONDITIONS))
    if len(ancestors) != 24 or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("expected one row per 24 ancestors × two labels × 15 conditions")
    for ancestor in ancestors:
        ids = {r["sample_id"].rsplit(":", 1)[0] for r in paired if r["ancestor_id"] == ancestor}
        if len(ids) != 1:
            raise ValueError(f"mismatched anchor IDs for {ancestor}")
    split_names = ("train", "calibration", "development_test")
    split = {ancestor: split_names[(i >= 16) + (i >= 20)] for i, ancestor in enumerate(ancestors)}
    return [dict(row, split=split[row["ancestor_id"]]) for row in paired]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = build(args.source)
    with args.output.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
