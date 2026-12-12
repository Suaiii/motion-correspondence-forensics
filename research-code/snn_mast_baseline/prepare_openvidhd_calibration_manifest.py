"""Select disjoint, source-ID-unique OpenVidHD real calibration clips."""

import argparse
import hashlib
import json
import re
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_links", type=Path)
    parser.add_argument("candidate_receipts", type=Path)
    parser.add_argument("near_duplicate_matches", type=Path)
    parser.add_argument("identity_audit", type=Path)
    parser.add_argument("output_manifest", type=Path)
    parser.add_argument("output_receipt", type=Path)
    args = parser.parse_args()
    if args.output_manifest.exists() or args.output_receipt.exists():
        raise FileExistsError("refusing to overwrite calibration manifest outputs")

    identity = json.loads(args.identity_audit.read_text())
    if (identity["candidate_clips"] != 1008
            or identity["candidate_distinct_source_ids"] != 1008
            or identity["exact_official_openvidhd_member_matches"] != 1008
            or identity["n3_ancestor_id_overlap"] != 0
            or identity["aigvdb_development_receipt_real_ancestor_overlap"] != 0):
        raise ValueError("source identity audit does not pass the expected disjointness contract")

    link_rows = read_jsonl(args.candidate_links)
    links = {row["source_id"]: row for row in link_rows}
    if len(links) != len(link_rows):
        raise ValueError("candidate links contain duplicate source IDs")
    receipts = {}
    for row in read_jsonl(args.candidate_receipts):
        if row["source_id"] in receipts:
            raise ValueError(f"duplicate candidate source ID: {row['source_id']}")
        receipts[row["source_id"]] = row
    if set(links) != set(receipts):
        raise ValueError("candidate link and media receipt source IDs differ")

    held = {source for pair in json.loads(args.near_duplicate_matches.read_text())
            for source in (pair["left"], pair["right"])}
    if len(held) != 4 or not held <= set(links):
        raise ValueError("expected four flagged, distinct candidate source IDs")

    selected = []
    for source in sorted(set(links) - held):
        link = links[source]
        receipt = receipts[source]
        match = CLIP_NAME.fullmatch(Path(link["release_clip"]).name)
        if match is None or match.group(1) != source:
            raise ValueError(f"release clip source-ID mismatch for {source}")
        # The upstream media receipt contains only source_id, path and hash.
        # Real-label and official test-only eligibility come from the pinned
        # release-link and identity audit inputs validated above.
        if receipt["sha256"] != link["sha256"]:
            raise ValueError(f"candidate media receipt mismatch for {source}")
        path = Path(receipt["path"]).resolve(strict=True)
        if digest(path) != receipt["sha256"]:
            raise ValueError(f"candidate media hash mismatch for {source}")
        selected.append(dict(
            sample_id=f"openvidhd:{source}",
            ancestor_id=f"youtube:{source}",
            path=str(path),
            label=0,
            condition="original",
            split="calibration",
            real_source="OpenVidHD_AIGVDBench_test_only",
            generator=None,
            expected_sha256=receipt["sha256"],
            sampling_policy="matched_3fps",
            source_video_id=source,
            openvidhd_member=link["release_clip"],
        ))

    ancestors = {row["ancestor_id"] for row in selected}
    if len(ancestors) != 1004 or len(selected) != 1004:
        raise ValueError("expected 1004 unique source ancestors after duplicate holdback")
    args.output_manifest.write_text("".join(json.dumps(row) + "\n" for row in selected))
    receipt = dict(
        candidate_clips=len(links),
        held_duplicate_clips=len(held),
        calibration_clips=len(selected),
        calibration_ancestors=len(ancestors),
        split="calibration",
        label=0,
        source="OpenVidHD via AIGVDBench official test-only source IDs",
        sampling_policy="matched_3fps",
        manifest_sha256=digest(args.output_manifest),
        candidate_links_sha256=digest(args.candidate_links),
        candidate_receipts_sha256=digest(args.candidate_receipts),
        near_duplicate_matches_sha256=digest(args.near_duplicate_matches),
        identity_audit_sha256=digest(args.identity_audit),
    )
    args.output_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
