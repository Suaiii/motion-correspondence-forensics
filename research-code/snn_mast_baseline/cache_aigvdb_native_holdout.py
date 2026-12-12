"""Qualify native frames and extract paired dense/sparse X-CLIP features."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from audit_native_windows import audit
from cache_native_pairs import normalize
from features import REVISION, encode, load_backbone
from run import audit_rows, digest


ARMS = {"real", "HunyuanVideo", "Wan2.1"}
FEATURES = ("residual", "video", "trajectory")


def ordered_sample_digest(rows):
    sample_ids = [row["sample_id"] for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("duplicate sample IDs in native cache")
    return hashlib.sha256(json.dumps(sample_ids, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def qualify(row):
    return audit(row)


def manifest_rows(plan, receipt, cohort_root):
    paths = {row["sample_id"]: row for row in receipt["verified_media"]}
    rows = []
    for row in plan:
        file = paths.get(row["sample_id"])
        if file is None:
            raise ValueError(f"media transfer receipt lacks sample: {row['sample_id']}")
        path = Path(file["path"])
        if not path.is_absolute():
            path = cohort_root / path
        path = path.resolve(strict=True)
        if not path.is_relative_to(cohort_root.resolve()):
            raise ValueError("verified media path escapes the cohort root")
        rows.append(dict(
            sample_id=row["sample_id"], ancestor_id=row["ancestor_id"],
            source_video_id=row["source_video_id"], official_member=row["official_member"],
            path=str(path), expected_sha256=file["sha256"], label=row["label"],
            condition="original", split=row["split"],
            real_source=row["real_source"], generator=row["generator"],
            archive_role=row["archive_role"],
        ))
    audit_rows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_manifest", type=Path)
    parser.add_argument("transfer_receipt", type=Path)
    parser.add_argument("cohort_root", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--minimum-train-ancestors", type=int, default=300)
    parser.add_argument("--minimum-calibration-ancestors", type=int, default=300)
    parser.add_argument("--minimum-evaluation-ancestors", type=int, default=800)
    parser.add_argument('--exact-grid', action='store_true')
    parser.add_argument('--pilot-per-split', type=int)
    args = parser.parse_args()
    if args.output_directory.exists():
        raise FileExistsError(args.output_directory)
    plan = [json.loads(line) for line in args.plan_manifest.read_text().splitlines() if line.strip()]
    transfer = json.loads(args.transfer_receipt.read_text())
    if transfer["remaining_files"] != 0 or transfer["verified_files"] != len(plan):
        raise ValueError("full transfer receipt is required before source qualification")
    rows = manifest_rows(plan, transfer, args.cohort_root)
    if args.pilot_per_split:
        ranked = sorted(rows, key=lambda row: hashlib.sha256(
            f"17:{row['ancestor_id']}".encode()).digest())
        pilots = defaultdict(set)
        selected = []
        for row in ranked:
            ancestors = pilots[row['split']]
            if row['ancestor_id'] in ancestors or len(ancestors) < args.pilot_per_split:
                ancestors.add(row['ancestor_id'])
                selected.append(row)
        rows = selected
    torch.set_num_threads(args.threads)
    args.output_directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.audit_workers) as pool:
        details = list(pool.map(qualify, rows))
    groups = defaultdict(list)
    for detail in details:
        groups[detail["ancestor_id"]].append(detail)
    candidate_groups = {}
    split_qualification = defaultdict(Counter)
    for ancestor, members in groups.items():
        split = members[0]["split"]
        expected_arms = {"real"} if split == "calibration" else ARMS
        by_arm = {row["archive_role"]: row for row in members}
        accepted = set(by_arm) == expected_arms and all(row["eligible"] for row in members)
        split_qualification[split]["native_pts_complete" if accepted else "native_pts_incomplete"] += 1
        if accepted:
            candidate_groups[ancestor] = sorted(members, key=lambda row: row["archive_role"])

    backbone = load_backbone(args.checkpoint, args.device)
    model_file = args.checkpoint / "model.safetensors"
    dense_features = {key: [] for key in FEATURES}
    sparse_features = {key: [] for key in FEATURES}
    accepted_ancestors = defaultdict(int)
    complete = []
    qualification = {row["sample_id"]: row for row in details}
    for done, (ancestor, members) in enumerate(sorted(candidate_groups.items()), 1):
        try:
            dense_frames = [normalize(row, exact_grid=args.exact_grid) for row in members]
            sparse_frames = [dense[row["sparse_repeat_map"]]
                             for dense, row in zip(dense_frames, members)]
            if any(tuple(frame.shape) != (8, 3, 224, 224) for frame in dense_frames + sparse_frames):
                raise ValueError("common normalization did not produce eight 224x224 RGB steps")
            pixels = torch.stack([frame for pair in zip(dense_frames, sparse_frames)
                                  for frame in pair]).to(args.device)
            output = encode(backbone, pixels)
        except (OSError, ValueError, RuntimeError) as error:
            for row in members:
                qualification[row["sample_id"]].update(
                    eligible=False, normalization_error=str(error))
            split_qualification[members[0]["split"]]["normalization_incomplete"] += 1
            continue
        for feature in FEATURES:
            paired = output[feature].cpu().reshape(len(members), 2, *output[feature].shape[1:])
            dense_features[feature].append(paired[:, 0])
            sparse_features[feature].append(paired[:, 1])
        complete.extend(members)
        accepted_ancestors[members[0]["split"]] += 1
        split_qualification[members[0]["split"]]["normalized_complete_ancestor"] += 1
        if done % 50 == 0 or done == len(candidate_groups):
            print(f"feature ancestors {done}/{len(candidate_groups)}, "
                  f"retained rows {len(complete)}", flush=True)

    minima = {"train": args.minimum_train_ancestors,
              "calibration": args.minimum_calibration_ancestors,
              "development_test": args.minimum_evaluation_ancestors}
    if not args.pilot_per_split and any(accepted_ancestors[split] < minimum for split, minimum in minima.items()):
        raise ValueError(f"normalized cohort below minimum split sizes: {dict(accepted_ancestors)}")
    # Each group appends features and metadata together. Preserve that order on disk.
    if args.expected_rows is not None and len(complete) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows} rows; extracted {len(complete)}")
    audit_rows([{key: row[key] for key in (
        "sample_id", "ancestor_id", "split", "label", "condition", "real_source", "generator",
        "path", "expected_sha256") } for row in complete])
    with (args.output_directory / "qualification.jsonl").open("x") as stream:
        for row in details:
            stream.write(json.dumps(qualification[row["sample_id"]]) + "\n")

    cohort_rows = [{key: row[key] for key in (
        "sample_id", "ancestor_id", "source_video_id", "official_member", "path",
        "expected_sha256", "label", "condition", "split", "real_source", "generator",
        "archive_role", "dense_ordinals", "sparse_ordinals", "dense_pts", "sparse_pts",
        "sparse_repeat_map", "dense_decoded_sha256") if key in row} for row in complete]
    order_sha256 = ordered_sample_digest(cohort_rows)
    caches = {}
    for name, feature_rows in (("dense", dense_features), ("sparse", sparse_features)):
        caches[name] = args.output_directory / f"{name}.pt"
        payload = {key: torch.cat(chunks) for key, chunks in feature_rows.items()}
        if any(tensor.shape[0] != len(cohort_rows) for tensor in payload.values()):
            raise ValueError(f"{name} feature and metadata row counts differ")
        payload["rows"] = cohort_rows
        payload["source"] = dict(
            plan_manifest_sha256=digest(args.plan_manifest),
            transfer_receipt_sha256=digest(args.transfer_receipt),
            ordered_sample_id_sha256=order_sha256,
            xclip_revision=REVISION,
            xclip_weight_sha256=digest(model_file),
            sampling=('linear RGB interpolation at exact 8 Hz targets' if args.exact_grid else
                      'last native frame at or before each 8 Hz target'),
            exact_grid=args.exact_grid,
            pilot_per_split=args.pilot_per_split,
        )
        with caches[name].open("xb") as stream:
            torch.save(payload, stream)
    summary = dict(
        plan_manifest_sha256=digest(args.plan_manifest),
        transfer_receipt_sha256=digest(args.transfer_receipt),
        transfer_verified_rows=len(rows),
        qualified_clip_rows=len(complete),
        complete_ancestors=Counter(row["split"] for row in cohort_rows
                                   if row["archive_role"] == "real"),
        complete_source_group_qualification=split_qualification,
        minimum_split_ancestors=minima,
        paired_cache_rows=len(cohort_rows),
        ordered_sample_id_sha256=order_sha256,
        dense_cache_sha256=digest(caches["dense"]),
        sparse_cache_sha256=digest(caches["sparse"]),
        qualification_sha256=digest(args.output_directory / "qualification.jsonl"),
        xclip_revision=REVISION,
        xclip_weight_sha256=digest(model_file),
        exact_grid=args.exact_grid,
        elapsed_seconds=perf_counter() - started,
        raw_media_remains_cloud_only=True,
    )
    (args.output_directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
