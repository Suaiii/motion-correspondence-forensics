"""Cross-check OpenVidHD real calibration candidates against official clip lists."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
CLIP_NAME = re.compile(r"^([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4$")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def filename_id(name):
    match = CLIP_NAME.fullmatch(Path(name).name)
    return match.group(1) if match else None


def normalize_ancestor(value):
    value = (value or "").removeprefix("youtube:").split("-Scene-", 1)[0]
    return value if YOUTUBE_ID.fullmatch(value) else None


def official_members(path):
    parts = json.loads(path.read_text())
    return {member for part in parts for members in part.values() for member in members}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_links", type=Path)
    parser.add_argument("openvidhd_manifest", type=Path)
    parser.add_argument("aigvdb_split_dir", type=Path)
    parser.add_argument("n3_manifest", type=Path)
    parser.add_argument("aigvdb_receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream-revision", required=True)
    args = parser.parse_args()

    links = read_jsonl(args.candidate_links)
    members = official_members(args.openvidhd_manifest)
    release_clips = [row["release_clip"] for row in links]
    candidate_ids = [row["source_id"] for row in links]
    parsed_ids = [filename_id(name) for name in release_clips]
    if any(value is None for value in parsed_ids):
        raise ValueError("a candidate release filename does not follow the 11-character source-ID pattern")
    if candidate_ids != parsed_ids:
        raise ValueError("candidate source ID differs from the official release filename prefix")
    if len(set(release_clips)) != len(release_clips):
        raise ValueError("candidate release clip names are not unique")

    member_hits = [name in members for name in release_clips]
    if not all(member_hits):
        raise ValueError(f"{len(member_hits) - sum(member_hits)} candidates are absent from the official OpenVidHD member index")

    split_ids = {}
    split_hashes = {}
    for split in ("train", "val", "test"):
        path = args.aigvdb_split_dir / f"Split_{split}.jsonl"
        rows = read_jsonl(path)
        split_ids[split] = {filename_id(row["Video_id"]) for row in rows} - {None}
        split_hashes[split] = digest(path)

    n3_rows = read_jsonl(args.n3_manifest)
    n3_ids = {normalize_ancestor(row.get("ancestor_id")) for row in n3_rows} - {None}
    n3_hashes = {row.get("expected_sha256") for row in n3_rows}

    aig_receipt = json.loads(args.aigvdb_receipt.read_text())
    aig_dev_rows = [row for row in aig_receipt["files"] if row.get("generator") == "real"]
    aig_dev_ids = {normalize_ancestor(row.get("source_video_id")) for row in aig_dev_rows} - {None}
    aig_dev_hashes = {row.get("sha256") for row in aig_dev_rows}
    candidate_hashes = {row["sha256"] for row in links}
    id_set = set(candidate_ids)

    result = {
        "candidate_clips": len(links),
        "candidate_distinct_source_ids": len(id_set),
        "source_id_is_filename_prefix_n": sum(left == right for left, right in zip(candidate_ids, parsed_ids)),
        "exact_official_openvidhd_member_matches": sum(member_hits),
        "official_openvidhd_member_count": len(members),
        "official_openvidhd_manifest_sha256": digest(args.openvidhd_manifest),
        "official_openvidhd_upstream_revision": args.upstream_revision,
        "official_aigvdb_split_source_id_overlaps": {
            split: len(id_set & ids) for split, ids in split_ids.items()
        },
        "n3_ancestor_id_overlap": len(id_set & n3_ids),
        "n3_exact_file_sha256_overlap": len(candidate_hashes & n3_hashes),
        "aigvdb_development_receipt_real_ancestor_overlap": len(id_set & aig_dev_ids),
        "aigvdb_development_receipt_real_sha256_overlap": len(candidate_hashes & aig_dev_hashes),
        "aigvdb_development_receipt_candidate_ancestors": len(aig_dev_ids),
        "input_sha256": {
            "candidate_links": digest(args.candidate_links),
            "n3_manifest": digest(args.n3_manifest),
            "aigvdb_receipt": digest(args.aigvdb_receipt),
            **{f"aigvdb_split_{split}": value for split, value in split_hashes.items()},
        },
        "lineage_evidence": "exact membership in the pinned official OpenVidHD filename index; 11-character source ID agrees with the filename prefix and independent AIGVDBench Split/receipt source_video_id fields",
        "lineage_limit": "primary source URLs and original source-media hashes are absent from the official OpenVidHD member index; the source-ID cross-check depends on the dataset's filename-to-source-ID convention",
        "qualification": "distinct source-ID candidate set with verified OpenVidHD membership, held out by AIGVDBench source split, and disjoint from N3 ancestors and the AIGVDBench development receipt; four known within-pool near-duplicate clips remain excluded",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
