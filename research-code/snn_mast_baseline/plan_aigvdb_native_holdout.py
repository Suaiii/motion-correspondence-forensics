"""Plan source-disjoint native-frame train/calibration/evaluation cohorts."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


VIDEO_NAME = re.compile(r"^([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4$")
ARMS = ("real", "HunyuanVideo", "Wan2.1")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_source_ids(paths):
    sources = set()
    for path in paths:
        for row in read_jsonl(path):
            source = row.get("source_video_id")
            if source is None:
                ancestor = row.get("ancestor_id", row.get("split_group_id", ""))
                source = ancestor.removeprefix("youtube:")
            if isinstance(source, str) and re.fullmatch(r"[A-Za-z0-9_-]{11}", source):
                sources.add(source)
    return sources


def load_catalog(path, archive_name):
    value = json.loads(path.read_text())
    if value["archive"] != archive_name:
        raise ValueError(f"archive catalog mismatch in {path}")
    result = {}
    for entry in value["members"]:
        name = entry["filename"].removeprefix("videos/")
        if name in result:
            raise ValueError(f"duplicate ZIP member in {archive_name}: {name}")
        result[name] = entry
    return value, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("prior_source_ledgers", nargs="+", type=Path)
    parser.add_argument("real_catalog", type=Path)
    parser.add_argument("hunyuan_catalog", type=Path)
    parser.add_argument("wan_catalog", type=Path)
    parser.add_argument("output_manifest", type=Path)
    parser.add_argument("output_receipt", type=Path)
    parser.add_argument("--training-ancestors", type=int, default=400)
    parser.add_argument("--calibration-ancestors", type=int, default=400)
    parser.add_argument("--evaluation-ancestors", type=int, default=1000)
    parser.add_argument("--selection-salt", default="r016-native-holdout-v1")
    args = parser.parse_args()
    if args.output_manifest.exists() or args.output_receipt.exists():
        raise FileExistsError("refusing to overwrite native holdout selection outputs")

    split_rows = {name: read_jsonl(args.split_root / f"Split_{name}.jsonl")
                  for name in ("train", "val", "test")}
    split_sources = {}
    test_names = defaultdict(set)
    for split, rows in split_rows.items():
        ids = set()
        for row in rows:
            match = VIDEO_NAME.fullmatch(row["Video_id"])
            if match is None:
                continue
            ids.add(match.group(1))
            if split == "test":
                test_names[match.group(1)].add(row["Video_id"])
        split_sources[split] = ids
    leaked_test_sources = split_sources["test"] & (
        split_sources["train"] | split_sources["val"])
    if len(leaked_test_sources) != 474:
        raise ValueError(f"unexpected official source split overlap count {len(leaked_test_sources)}")

    prior_sources = read_source_ids(args.prior_source_ledgers)
    catalogs = {}
    indexes = {}
    archive_names = ("real", "HunyuanVideo", "Wan2.1")
    for name, path in zip(archive_names,
                          (args.real_catalog, args.hunyuan_catalog, args.wan_catalog)):
        catalogs[name], indexes[name] = load_catalog(path, name)

    candidates = []
    for source, names in test_names.items():
        if source in leaked_test_sources or source in prior_sources:
            continue
        paired_names = sorted(name for name in names
                              if all(name in indexes[arm] for arm in ARMS))
        if not paired_names:
            continue
        name = min(paired_names,
                   key=lambda item: hashlib.sha256(
                       f"{args.selection_salt}|{source}|{item}".encode()).digest())
        candidates.append((source, name))
    candidates.sort(key=lambda item: hashlib.sha256(
        f"{args.selection_salt}|{item[0]}".encode()).digest())
    required = args.training_ancestors + args.calibration_ancestors + args.evaluation_ancestors
    if len(candidates) < required:
        raise ValueError(f"need {required} sources for requested roles, found {len(candidates)}")

    partitions = [
        ("train", args.training_ancestors),
        ("calibration", args.calibration_ancestors),
        ("development_test", args.evaluation_ancestors),
    ]
    manifest = []
    cursor = 0
    for split, count in partitions:
        for source, name in candidates[cursor:cursor + count]:
            roles = ("real",) if split == "calibration" else ARMS
            for role in roles:
                item = indexes[role][name]
                match = VIDEO_NAME.fullmatch(name)
                if match is None or match.group(1) != source:
                    raise ValueError(f"official video filename source ID mismatch: {name}")
                manifest.append(dict(
                    sample_id=f"aigvdb:{source}:{name}:{role}",
                    ancestor_id=f"youtube:{source}",
                    source_video_id=source,
                    official_member=name,
                    archive_role=role,
                    archive_name=catalogs[role]["archive"],
                    archive_revision=catalogs[role]["revision"],
                    archive_url=catalogs[role]["url"],
                    member_size=item["file_size"],
                    member_compressed_size=item["compress_size"],
                    member_crc32=f"{item['crc32']:08x}",
                    local_header_offset=item["header_offset"],
                    compression=item["compression"],
                    generator=role if role != "real" else None,
                    real_source="AIGVDBench_real_test_only_unseen" if role == "real" else None,
                    label=0 if role == "real" else 1,
                    split=split,
                    condition="original",
                ))
        cursor += count

    assignments = defaultdict(set)
    for row in manifest:
        assignments[row["ancestor_id"]].add(row["split"])
    if len(assignments) != required or any(len(splits) != 1 for splits in assignments.values()):
        raise ValueError("source ancestors are not unique across the assigned cohort roles")

    args.output_manifest.write_text("".join(json.dumps(row) + "\n" for row in manifest))
    result = dict(
        official_revision=catalogs["real"]["revision"],
        selection_salt=args.selection_salt,
        selection="SHA256-sorted source IDs after excluding official train/val overlaps and prior R-016 source IDs",
        official_split_sha256={name: digest(args.split_root / f"Split_{name}.jsonl")
                               for name in split_rows},
        official_test_sources_excluded_by_train_or_validation_overlap=len(leaked_test_sources),
        prior_source_ids_excluded=len(prior_sources),
        candidate_common_video_members=len(candidates),
        requested_ancestor_counts={name: count for name, count in partitions},
        assigned_source_ancestors=len(assignments),
        split_rows=Counter(row["split"] for row in manifest),
        arm_rows=Counter(row["archive_role"] for row in manifest),
        manifest_sha256=digest(args.output_manifest),
        source_id_ledger_sha256={str(path): digest(path) for path in args.prior_source_ledgers},
        archive_catalog_sha256={name: digest(path) for name, path in zip(
            archive_names, (args.real_catalog, args.hunyuan_catalog, args.wan_catalog))},
    )
    args.output_receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
