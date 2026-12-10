"""Count available real-source candidates before provenance and calibration approval."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re

from audit_native_windows import file_hash, read_jsonl, select_frames


YOUTUBE = re.compile(r"[A-Za-z0-9_-]{11}")
UPSTREAM_CLIP = re.compile(r"^([A-Za-z0-9_-]{11})_\d+_")


def youtube_id(value):
    value = (value or "").removeprefix("youtube:").split("-Scene-", 1)[0]
    return value if YOUTUBE.fullmatch(value) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("n3", type=Path)
    parser.add_argument("n2_receipt", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument("--upstream-splits", type=Path, help="audit candidate origin IDs against published AIGVDBench split filenames")
    parser.add_argument("--candidate-list", type=Path, help="write test-only filename candidates for content review")
    args = parser.parse_args()
    if args.candidate_list is not None and args.upstream_splits is None:
        parser.error("--candidate-list requires --upstream-splits")
    n3 = read_jsonl(args.n3)
    n2 = json.loads(args.n2_receipt.read_text())["files"]
    historical = read_jsonl(args.historical)
    seen_ids = {
        "n3": {youtube_id(r["ancestor_id"]) for r in n3} - {None},
        "aig_dev_receipt": {youtube_id(r["source_video_id"]) for r in n2} - {None},
        "v1": {youtube_id(r.get("vript_clip_id")) for r in historical} - {None},
    }
    seen_hashes = {
        "n3": {r["expected_sha256"] for r in n3},
        "aig_dev_receipt": {r["sha256"] for r in n2},
        "v1": {r["sha256"] for r in historical},
    }
    rows = [r for r in read_jsonl(args.candidate) if r["label"] == "real"]
    excluded, evidence_levels, overlap = Counter(), Counter(), Counter()
    eligible_ids = set()
    eligible_hashes = set()
    eligible_rows = {}
    for row in rows:
        candidate_id = youtube_id(row["source_video_id_candidate"])
        evidence_levels[row["source_video_id_evidence"]] += 1
        if candidate_id is None or row["status"] != "qc_pass" or row["formal_final_set"]:
            excluded["invalid_candidate_receipt"] += 1
            continue
        matching = {pool for pool in seen_ids if candidate_id in seen_ids[pool]
                    or row["sha256"] in seen_hashes[pool]}
        overlap.update(matching)
        if matching:
            excluded["exact_id_or_hash_overlap"] += 1
            continue
        if candidate_id in eligible_ids or row["sha256"] in eligible_hashes:
            excluded["within_pool_exact_duplicate"] += 1
            continue
        if not Path(row["path"]).is_file():
            excluded["local_media_missing"] += 1
            continue
        probe = row["ffprobe"]
        try:
            if not probe["integer_pts_complete"] or probe["best_effort_timestamp_used_as_native"]:
                raise ValueError("unverified native timestamps")
            select_frames(probe["pts"], Fraction(probe["time_base"]))
        except (ValueError, KeyError, ZeroDivisionError):
            excluded["one_second_native_grid_ineligible"] += 1
            continue
        eligible_ids.add(candidate_id)
        eligible_hashes.add(row["sha256"])
        eligible_rows[candidate_id] = {
            "source_id": candidate_id, "path": row["path"], "sha256": row["sha256"],
        }
    result = dict(
        real_rows=len(rows), available_candidates=len(eligible_ids), exclusions=excluded,
        overlaps_by_pool=overlap, candidate_ancestor_evidence=evidence_levels,
        sha256={name: file_hash(getattr(args, name))
                for name in ("candidate", "n3", "n2_receipt", "historical")},
        status="receipt_based_inventory",
    )
    if args.upstream_splits is not None:
        split_ids, source_hashes = {}, {}
        for split in ("train", "val", "test"):
            path = args.upstream_splits / f"Split_{split}.jsonl"
            matches = [UPSTREAM_CLIP.match(row["Video_id"]) for row in read_jsonl(path)]
            split_ids[split] = {match[1] for match in matches if match}
            source_hashes[split] = file_hash(path)
        external = split_ids["train"] | split_ids["val"]
        result["upstream_filename_audit"] = dict(
            distinct_ids={name: len(ids) for name, ids in split_ids.items()},
            available_overlaps={name: len(eligible_ids & ids) for name, ids in split_ids.items()},
            available_with_train_or_val_origin=len(eligible_ids & external),
            available_with_test_only_origin=len((eligible_ids & split_ids["test"]) - external),
            available_unmatched=len(eligible_ids - set.union(*split_ids.values())),
            split_file_sha256=source_hashes,
            evidence="candidate IDs derived from filenames",
        )
        if args.candidate_list is not None:
            test_only = sorted((eligible_ids & split_ids["test"]) - external)
            with args.candidate_list.open("x") as handle:
                for source_id in test_only:
                    handle.write(json.dumps(eligible_rows[source_id]) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
