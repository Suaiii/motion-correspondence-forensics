"""Select unseen AIGVDBench real sources from the official test-only split."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


VIDEO_SOURCE = re.compile(r"^([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4$")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def source_ids_from_split(path):
    sources = set()
    for row in read_jsonl(path):
        match = VIDEO_SOURCE.fullmatch(row["Video_id"])
        if match:
            sources.add(match.group(1))
    return sources


def observed_sources(path):
    sources = set()
    for row in read_jsonl(path):
        source = row.get("source_video_id")
        if source is None:
            ancestor = row.get("ancestor_id", row.get("split_group_id", ""))
            source = ancestor.removeprefix("youtube:")
        if VIDEO_SOURCE.fullmatch(f"{source}_0_0to0.mp4"):
            sources.add(source)
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("n3_manifest", type=Path)
    parser.add_argument("n2_manifest", type=Path)
    parser.add_argument("h1_samples", type=Path)
    parser.add_argument("h3_responses", type=Path)
    parser.add_argument("output_manifest", type=Path)
    parser.add_argument("output_receipt", type=Path)
    parser.add_argument("--expected-count", type=int, default=325)
    args = parser.parse_args()
    if args.output_manifest.exists() or args.output_receipt.exists():
        raise FileExistsError("refusing to overwrite calibration manifest outputs")

    official_root = args.data_root / "data/video_evidence_expansion_20261008/sources/AIGVDBench"
    official_train = source_ids_from_split(official_root / "Split_train.jsonl")
    official_validation = source_ids_from_split(official_root / "Split_val.jsonl")
    official_test = source_ids_from_split(official_root / "Split_test.jsonl")
    allowed_test_sources = official_test - official_train - official_validation

    excluded_prior = (observed_sources(args.n3_manifest)
                      | observed_sources(args.n2_manifest)
                      | observed_sources(args.h1_samples)
                      | observed_sources(args.h3_responses))
    aigvdb_root = args.data_root / "data/dev_test/aigvdbench"
    receipt = json.loads((aigvdb_root / "RECEIPT.json").read_text())
    by_source = defaultdict(list)
    for row in receipt["files"]:
        by_source[row["source_video_id"]].append(row)
    candidates = []
    real_only_test_sources = set()
    for source, rows in by_source.items():
        if {row["generator"] for row in rows} != {"real"} or source not in allowed_test_sources:
            continue
        real_only_test_sources.add(source)
        if source in excluded_prior:
            continue
        item = min(rows, key=lambda row: row["video_id"])
        path = (aigvdb_root / item["local_path"]).resolve(strict=True)
        if not path.is_relative_to(aigvdb_root.resolve()):
            raise ValueError("candidate media path escapes AIGVDBench data root")
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"AIGVDBench source media does not match its receipt: {source}")
        match = VIDEO_SOURCE.fullmatch(item["video_id"])
        if match is None or match.group(1) != source:
            raise ValueError(f"source ID differs from official split member name: {source}")
        candidates.append(dict(
            sample_id=f"aigvdb-real:{source}",
            ancestor_id=f"youtube:{source}",
            path=str(path),
            label=0,
            condition="original",
            split="calibration",
            real_source="AIGVDBench_real_test_only_unseen",
            generator=None,
            expected_sha256=item["sha256"],
            sampling_policy="matched_3fps",
            source_video_id=source,
            official_member=item["video_id"],
        ))
    candidates.sort(key=lambda row: row["source_video_id"])
    if len(candidates) != args.expected_count:
        raise ValueError(f"expected {args.expected_count} eligible ancestors, found {len(candidates)}")
    if (len({row["ancestor_id"] for row in candidates}) != len(candidates)
            or len({row["expected_sha256"] for row in candidates}) != len(candidates)):
        raise ValueError("calibration candidates are not source- and media-unique")

    args.output_manifest.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    result = dict(
        official_aigvdb_revision=receipt["revision"],
        source="AIGVDBench real release, official test-only source IDs",
        raw_official_split_counts=dict(train=len(official_train), validation=len(official_validation),
                                       test=len(official_test)),
        official_test_sources_excluded_by_train_or_validation_overlap=len(
            official_test & (official_train | official_validation)),
        prior_r016_source_ids_in_official_test_only_universe=len(
            excluded_prior & allowed_test_sources),
        real_only_test_source_candidates_before_prior_exclusion=len(real_only_test_sources),
        prior_r016_candidate_ancestors_excluded=len(real_only_test_sources & excluded_prior),
        candidate_downloaded_sources=len(by_source),
        calibration_clips=len(candidates),
        calibration_ancestors=len({row["ancestor_id"] for row in candidates}),
        split="calibration",
        label=0,
        sampling_policy="matched_3fps",
        manifest_sha256=digest(args.output_manifest),
        official_train_sha256=digest(official_root / "Split_train.jsonl"),
        official_validation_sha256=digest(official_root / "Split_val.jsonl"),
        official_test_sha256=digest(official_root / "Split_test.jsonl"),
        download_receipt_sha256=digest(aigvdb_root / "RECEIPT.json"),
        n3_manifest_sha256=digest(args.n3_manifest),
        n2_manifest_sha256=digest(args.n2_manifest),
        h1_samples_sha256=digest(args.h1_samples),
        h3_responses_sha256=digest(args.h3_responses),
        selector_source_sha256=digest(Path(__file__)),
    )
    args.output_receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
