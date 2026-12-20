"""Rebuild full B8 signatures and score-blind cross-library candidate routes."""

from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
B8_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1"
RUN_NAME = "full-screen-03"
RUN_ID = f"b8_screen_replay_v1/{RUN_NAME}"
STAGE_ROOT = B8_ROOT / RUN_NAME
RUN = STAGE_ROOT / "results"
CONFIG = STAGE_ROOT / "B8_FULL_SCREEN_CONFIG_03.json"
PILOT_RECEIPT = B8_ROOT / "attempt-06/pilot-audit.json"
N3 = ROOT / "runs/r016_training_20261201/n3"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B7 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
N3_MANIFEST_SHA = "0a25b5dc21d99c6abeed429e940fcc877faae523bb7e3099c22080979d43c838"
N3_FEATURES_SHA = "5b0998a8dacd7fde618fb72d9472c2b85dbb3aed9dd35c8c913af2c9f9ff06d9"
CURRENT_CACHE_SHA = "bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7"
QUALIFICATION_SHA = "2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622"
XCLIP_SHA = "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
sys.path.insert(0, str(ROOT / "runs/r016_training_20261201/code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from b8_screen_audit import (  # noqa: E402
    b4_signature,
    b7_regression_audit,
    decode_target_frames,
    hash_health,
    lineage_tokens,
    multitime_signature,
    n3_signature,
    read_jsonl,
    sha,
    verify_frozen_assets,
    verify_library_denominators,
    wilson,
    write_json,
)
from b8_screen_core import (  # noqa: E402
    first_window_hit_mask,
    normalize_embeddings,
    strict_increasing_triple,
)
from b8_full_screen_verify import (  # noqa: E402
    rebuild_full_routes,
    route_digest,
    select_negative_pairs,
)


def guard_resources():
    import shutil

    usage = shutil.disk_usage(B8_ROOT)
    if usage.free < 40 * (1 << 30):
        raise RuntimeError(f"Cloud free-space stop line reached: {usage.free}")
    size = sum(path.stat().st_size for path in B8_ROOT.rglob("*") if path.is_file())
    if size > (1 << 30):
        raise RuntimeError(f"B8 root exceeded 1 GiB stop line: {size}")
    return usage.free, size


def _media_sha(row):
    return sha(Path(row["path"]))


def _encode_jsonl(path, records):
    with Path(path).open("x") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def _preflight():
    config = json.loads(CONFIG.read_text())
    if config["run_id"] != RUN_ID:
        raise ValueError("full-screen run ID differs from frozen config")
    if config["pilot_gate"]["receipt_sha256"] != sha(PILOT_RECEIPT):
        raise ValueError("attempt-06 pilot receipt SHA differs from frozen config")
    pilot = json.loads(PILOT_RECEIPT.read_text())
    if pilot.get("pilot_pass") is not True:
        raise ValueError("attempt-06 pilot gate did not pass")
    commit = (STAGE_ROOT / "commit").read_text().strip()
    if commit != config["source_commit"]:
        raise ValueError("staged source commit differs from frozen config")
    prereg = STAGE_ROOT / Path(config["preregistration"]).name
    if sha(prereg) != config["preregistration_sha256"]:
        raise ValueError("staged pre-registration SHA differs from frozen config")
    source_hashes = config["source_sha256"]
    for name, expected in source_hashes.items():
        actual = sha(STAGE_ROOT / name)
        if actual != expected:
            raise ValueError(f"staged source SHA mismatch for {name}: {actual}")
    assets = verify_frozen_assets()
    free_bytes, root_bytes = guard_resources()
    if RUN.exists():
        raise FileExistsError(f"full-screen output directory already exists: {RUN}")
    return {
        "run_id": config["run_id"],
        "source_commit": commit,
        "config_sha256": sha(CONFIG),
        "source_sha256": source_hashes,
        "pilot_receipt_sha256": sha(PILOT_RECEIPT),
        "pilot_pass": True,
        "frozen_asset_sha256": assets,
        "cloud_free_bytes_before": free_bytes,
        "b8_root_bytes_before": root_bytes,
        "output_directory_was_absent": True,
    }


def _full_records(n3, current, qualifications):
    query_records, target_records, failures = [], [], []
    n3_rows = [
        (index, row) for index, row in enumerate(n3["rows"])
        if row["split"] == "train" and row.get("condition", "original") == "original"
    ]
    if len(n3_rows) != 19560:
        raise ValueError(f"N3 training denominator changed: {len(n3_rows)}")
    for position, (cache_index, row) in enumerate(n3_rows, 1):
        record = {
            "cache_index": cache_index,
            "sample_id": row["sample_id"],
            "ancestor_id": row["ancestor_id"],
            "source_role": row.get("real_source") or row.get("generator"),
            "identity_fields": {
                key: row.get(key) for key in (
                    "sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                    "original_sha256", "source_sha256", "dataset_member", "path",
                )
            },
            "path": row["path"],
            "expected_sha256": row.get("expected_sha256"),
            "source_sha_match": False,
            "first_window_pts": [],
            "first_window_hashes": None,
            "first_window_failure": None,
            "multitime_pts": [],
            "multitime_hashes": [],
            "multitime_failures": [],
            "duration_short_clip": False,
        }
        try:
            record["source_sha_match"] = _media_sha(row) == row.get("expected_sha256")
            if not record["source_sha_match"]:
                raise ValueError("source media SHA differs from frozen N3 row")
            pts, hashes = n3_signature(row)
            record["first_window_pts"] = pts
            record["first_window_hashes"] = hashes.tolist()
        except Exception as error:
            record["first_window_failure"] = repr(error)
            failures.append({
                "pool": "N3", "cache_index": cache_index,
                "sample_id": row["sample_id"], "stage": "first_window",
                "reason": repr(error),
            })
        try:
            multi_pts, multi_hashes, multi_failures = multitime_signature(row)
            record["multitime_pts"] = list(multi_pts)
            record["multitime_hashes"] = multi_hashes.tolist()
            record["multitime_failures"] = multi_failures
            record["duration_short_clip"] = "short_clip_under_1s" in multi_failures
        except Exception as error:
            record["multitime_failures"] = [repr(error)]
            failures.append({
                "pool": "N3", "cache_index": cache_index,
                "sample_id": row["sample_id"], "stage": "multitime",
                "reason": repr(error),
            })
        query_records.append(record)
        if position % 100 == 0:
            print(f"rebuilt N3 signatures {position}/{len(n3_rows)}", flush=True)
            guard_resources()

    for cache_index, row in enumerate(current["rows"]):
        qualification = qualifications.get(row["sample_id"])
        record = {
            "cache_index": cache_index,
            "sample_id": row["sample_id"],
            "ancestor_id": row["ancestor_id"],
            "split": row["split"],
            "role": row.get("archive_role") or row.get("generator") or "real",
            "identity_fields": {
                key: row.get(key) for key in (
                    "sample_id", "ancestor_id", "source_video_id", "expected_sha256",
                    "original_sha256", "source_sha256", "dataset_member", "path",
                )
            },
            "path": row["path"],
            "expected_sha256": row.get("expected_sha256"),
            "source_sha_match": False,
            "first_window_pts": [],
            "first_window_hashes": None,
            "first_window_failure": None,
            "multitime_pts": [],
            "multitime_hashes": [],
            "multitime_failures": [],
            "duration_short_clip": False,
        }
        try:
            if qualification is None:
                raise ValueError("current qualification row missing or ineligible")
            record["source_sha_match"] = _media_sha(row) == row.get("expected_sha256")
            if not record["source_sha_match"]:
                raise ValueError("source media SHA differs from frozen current row")
            pts, hashes = b4_signature(qualification)
            record["first_window_pts"] = pts
            record["first_window_hashes"] = hashes.tolist()
        except Exception as error:
            record["first_window_failure"] = repr(error)
            failures.append({
                "pool": "current", "cache_index": cache_index,
                "sample_id": row["sample_id"], "split": row["split"],
                "stage": "first_window", "reason": repr(error),
            })
        try:
            if qualification is None:
                raise ValueError("current qualification row missing or ineligible")
            multi_pts, multi_hashes, multi_failures = multitime_signature(qualification)
            record["multitime_pts"] = list(multi_pts)
            record["multitime_hashes"] = multi_hashes.tolist()
            record["multitime_failures"] = multi_failures
            record["duration_short_clip"] = "short_clip_under_1s" in multi_failures
        except Exception as error:
            record["multitime_failures"] = [repr(error)]
            failures.append({
                "pool": "current", "cache_index": cache_index,
                "sample_id": row["sample_id"], "split": row["split"],
                "stage": "multitime", "reason": repr(error),
            })
        target_records.append(record)
        if (cache_index + 1) % 100 == 0:
            print(f"rebuilt current signatures {cache_index + 1}/{len(current['rows'])}",
                  flush=True)
            guard_resources()
    return query_records, target_records, failures


def _legacy_pair_ids():
    partial = B7 / "attempt-2/screen-candidates.partial.json"
    data = json.loads(partial.read_text())
    return {
        (row["n3_sample"], row["current_sample"])
        for row in data["positive_candidates"]
    }


def _legacy_negative_pairs():
    controls = json.loads((B7 / "replay-v2/screen-controls.json").read_text())
    return {
        (item["n3_sample"], item["current_sample"])
        for item in controls["negative_control_pairs"]
    }


def _set_to_array(values):
    if not values:
        return np.empty(0, dtype="<u8")
    return np.asarray(sorted(values), dtype="<u8")


def _contact_sheet(query, target, destination, number):
    from PIL import Image, ImageDraw

    left = query["path"]
    right = target["path"]
    rows = []
    for source in (left, right):
        _, pts, frames, failures = decode_target_frames(
            {"path": source}, [0.0, 1 / 3, 2 / 3, 1.0]
        )
        if failures or len(frames) != 4:
            raise ValueError(f"review contact decode failed: {failures}")
        rows.append(frames)
    canvas = Image.new("RGB", (640, 198), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"Blind full-library candidate {number:06d}", fill="white")
    for line, frames in enumerate(rows):
        for column, frame in enumerate(frames):
            frame_array = frame.to_ndarray(format="rgb24") if hasattr(frame, "to_ndarray") else frame
            tile = Image.fromarray(frame_array).convert("RGB").resize(
                (160, 90), Image.Resampling.LANCZOS
            )
            canvas.paste(tile, (column * 160, 18 + line * 90))
    canvas.save(destination, format="JPEG", quality=84, optimize=True)
    return sha(destination)


def full_screen():
    started = time.monotonic()
    free_before, root_bytes_before = guard_resources()
    pre_run = json.loads((RUN / "pre-run.json").read_text())
    asset_hashes = verify_frozen_assets()
    n3 = torch.load(N3 / "features.pt", map_location="cpu", weights_only=True, mmap=True)
    current = torch.load(CURRENT, map_location="cpu", weights_only=True, mmap=True)
    denominators = verify_library_denominators(n3, current)
    qualifications = {
        row["sample_id"]: row for row in read_jsonl(QUALIFICATION) if row.get("eligible")
    }
    queries, targets, decode_failures = _full_records(n3, current, qualifications)
    if len(queries) != 19560 or len(targets) != 4597:
        raise ValueError("full signature coverage denominator mismatch")
    _encode_jsonl(RUN / "n3-signatures.jsonl", queries)
    _encode_jsonl(RUN / "current-signatures.jsonl", targets)

    query_hashes = [
        np.asarray(row["first_window_hashes"], dtype="<u8")
        if row["first_window_hashes"] is not None else None for row in queries
    ]
    target_hashes = [
        np.asarray(row["first_window_hashes"], dtype="<u8")
        if row["first_window_hashes"] is not None else None for row in targets
    ]
    first_valid = [index for index, value in enumerate(target_hashes) if value is not None]
    packed_valid = (
        np.stack([target_hashes[index] for index in first_valid])
        if first_valid else np.empty((0, 4, 4), dtype="<u8")
    )
    query_vectors = normalize_embeddings(np.stack([
        n3["video"][row["cache_index"]].numpy() for row in queries
    ]))
    target_vectors = normalize_embeddings(current["video"].numpy())

    candidate_routes = {
        name: set() for name in (
            "direct_lineage", "direct_media_sha", "embedding_top50",
            "first_window_embedding", "first_window_hash",
        )
    }
    token_index = {}
    media_index = {}
    for target_index, row in enumerate(targets):
        for token in lineage_tokens(row["identity_fields"]):
            token_index.setdefault(token, set()).add(target_index)
        for field in ("expected_sha256", "original_sha256", "source_sha256"):
            value = row["identity_fields"].get(field)
            if value:
                media_index.setdefault((field, value), set()).add(target_index)

    similarities = np.empty(len(targets), dtype=np.float32)
    for query_index, query in enumerate(queries):
        for token in lineage_tokens(query["identity_fields"]):
            candidate_routes["direct_lineage"].update(
                query_index * len(targets) + target_index
                for target_index in token_index.get(token, ())
            )
        for field in ("expected_sha256", "original_sha256", "source_sha256"):
            value = query["identity_fields"].get(field)
            if value:
                candidate_routes["direct_media_sha"].update(
                    query_index * len(targets) + target_index
                    for target_index in media_index.get((field, value), ())
                )
        similarities[:] = target_vectors @ query_vectors[query_index]
        order = np.lexsort((np.arange(len(targets), dtype=np.int64), -similarities))[:50]
        candidate_routes["embedding_top50"].update(
            query_index * len(targets) + int(target_index) for target_index in order
        )
        candidate_routes["first_window_embedding"].update(
            query_index * len(targets) + int(target_index)
            for target_index in np.flatnonzero(similarities >= .985)
        )
        if query_hashes[query_index] is not None:
            flags = first_window_hit_mask(query_hashes[query_index], packed_valid)
            candidate_routes["first_window_hash"].update(
                query_index * len(targets) + first_valid[position]
                for position in np.flatnonzero(flags)
            )
        if (query_index + 1) % 250 == 0:
            print(f"full candidate routes {query_index + 1}/{len(queries)}", flush=True)
            guard_resources()

    main_union = set().union(*candidate_routes.values())
    if len(candidate_routes["embedding_top50"]) != 978000:
        raise AssertionError("full top-50 route count is not 978,000")

    independent_routes = rebuild_full_routes(
        queries,
        targets,
        np.stack([n3["video"][row["cache_index"]].numpy() for row in queries]),
        current["video"].numpy(),
        50,
    )
    for name, pairs in candidate_routes.items():
        if pairs != independent_routes[name]:
            raise AssertionError(
                f"full independent route mismatch for {name}: "
                f"{len(pairs)} vs {len(independent_routes[name])}"
            )
    union_digest = {
        name: route_digest(pairs) for name, pairs in candidate_routes.items()
    }
    if main_union != set().union(*independent_routes.values()):
        raise AssertionError("full independent union mismatch")

    legacy_pairs = _legacy_pair_ids()
    n3_id_index = {row["sample_id"]: index for index, row in enumerate(queries)}
    current_id_index = {row["sample_id"]: index for index, row in enumerate(targets)}
    legacy_keys = {
        n3_id_index[left] * len(targets) + current_id_index[right]
        for left, right in legacy_pairs
        if left in n3_id_index and right in current_id_index
    }
    legacy_negative_pairs = _legacy_negative_pairs()
    legacy_negative_keys = {
        n3_id_index[left] * len(targets) + current_id_index[right]
        for left, right in legacy_negative_pairs
        if left in n3_id_index and right in current_id_index
    }
    report_pairs = []
    candidate_counts = Counter()
    overlap_counts = Counter()
    for pair_id in sorted(main_union):
        query_index, target_index = divmod(pair_id, len(targets))
        query, target = queries[query_index], targets[target_index]
        query_multi = query["multitime_hashes"]
        target_multi = target["multitime_hashes"]
        multi_valid = (
            len(query_multi) >= 3 and len(query_multi) == len(query["multitime_pts"])
            and len(target_multi) >= 3 and len(target_multi) == len(target["multitime_pts"])
        )
        multi = strict_increasing_triple(
            query["multitime_pts"], target["multitime_pts"],
            np.asarray(query_multi, dtype="<u8"), np.asarray(target_multi, dtype="<u8"),
        ) if multi_valid else {"detected": False, "witness": None}
        bits = [name for name, pairs in candidate_routes.items() if pair_id in pairs]
        split = target["split"]
        candidate_counts[(split, "all")] += 1
        for route in bits:
            candidate_counts[(split, route)] += 1
        if multi["detected"]:
            candidate_counts[(split, "strict_multitime")] += 1
        old_pair = (query["sample_id"], target["sample_id"]) in legacy_pairs
        if old_pair:
            overlap_counts[(split, "legacy_21050_carried")] += 1
        else:
            overlap_counts[(split, "new_candidate_pairs")] += 1
        report_pairs.append({
            "n3_index": query_index, "current_index": target_index,
            "split": split, "routes": bits,
            "strict_multitime_evaluable": multi_valid,
            "strict_multitime_detected": multi["detected"],
            "strict_multitime_witness": multi["witness"],
            "legacy_candidate": old_pair,
            "query_id": query["sample_id"], "current_id": target["sample_id"],
        })
        if len(report_pairs) % 50000 == 0:
            print(f"independent multitime checks {len(report_pairs)}/{len(main_union)}", flush=True)
            guard_resources()

    write_rows = RUN / "candidate-pairs.jsonl"
    _encode_jsonl(write_rows, report_pairs)
    substantial = [
        row for row in report_pairs
        if not row["legacy_candidate"]
        and (
            row["strict_multitime_detected"]
            or "direct_lineage" in row["routes"]
            or "direct_media_sha" in row["routes"]
            or "first_window_embedding" in row["routes"]
            or "first_window_hash" in row["routes"]
        )
    ]
    review_root = RUN / "full-blind-review"
    review_root.mkdir(exist_ok=False)
    review_sheet_rows, review_answer = [], []
    query_path = {row["sample_id"]: row["path"] for row in queries}
    target_path = {row["sample_id"]: row["path"] for row in targets}
    for number, row in enumerate(substantial, 1):
        output = review_root / f"candidate-{number:06d}.jpg"
        try:
            digest = _contact_sheet(
                {"path": query_path[row["query_id"]]},
                {"path": target_path[row["current_id"]]},
                output, number,
            )
            failure = ""
        except Exception as error:
            digest = ""
            failure = repr(error)
            output.unlink(missing_ok=True)
        pair_id = hashlib.sha256(
            f"B8-full-blind-v1|{row['query_id']}|{row['current_id']}".encode()
        ).hexdigest()
        review_sheet_rows.append({
            "pair_id": pair_id,
            "contact_sheet": str(output.relative_to(RUN)) if digest else "",
            "contact_sheet_sha256": digest,
            "render_failure": failure,
            "visual_decision": "",
            "reason": "",
        })
        review_answer.append({
            "pair_id": pair_id,
            "query_id": row["query_id"],
            "current_id": row["current_id"],
            "query_path": query_path[row["query_id"]],
            "current_path": target_path[row["current_id"]],
            "current_split": row["split"],
            "candidate_routes": row["routes"],
            "strict_multitime_witness": row["strict_multitime_witness"],
        })
        if number % 100 == 0:
            guard_resources()
    with (review_root / "blind-review.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "pair_id", "contact_sheet", "contact_sheet_sha256",
                "render_failure", "visual_decision", "reason",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(review_sheet_rows)
    answer_path = RUN / "truth-private/full-review-answer-key.json"
    answer_path.parent.mkdir(mode=0o700, exist_ok=False)
    write_json(answer_path, {"pairs": review_answer})
    answer_path.chmod(0o600)

    candidate_pair_indices = {
        divmod(pair_id, len(targets)) for pair_id in main_union
    }
    excluded_pair_indices = {
        divmod(pair_id, len(targets))
        for pair_id in legacy_keys | legacy_negative_keys
    }
    query_ids = [row["sample_id"] for row in queries]
    target_ids = [row["sample_id"] for row in targets]
    hard_negative_indices = select_negative_pairs(
        query_ids, target_ids, candidate_pair_indices, excluded_pair_indices,
        count=200, prefix="B8-hard-negative-v1", inside_candidates=True,
    )
    external_negative_indices = select_negative_pairs(
        query_ids, target_ids, candidate_pair_indices, excluded_pair_indices,
        count=200, prefix="B8-negative-v1", inside_candidates=False,
    )
    negative_manifest_rows, negative_answer_rows = [], []
    negative_samples = [
        (left, right, "candidate_union_hard_negative")
        for left, right in hard_negative_indices
    ] + [
        (left, right, "candidate_union_external_negative")
        for left, right in external_negative_indices
    ]
    negative_samples.sort(key=lambda item: hashlib.sha256(
        f"B8-full-review-order-v1|{query_ids[item[0]]}|{target_ids[item[1]]}".encode()
    ).digest())
    for number, (query_index, target_index, kind) in enumerate(negative_samples, 1):
        query, target = queries[query_index], targets[target_index]
        pair_id = hashlib.sha256(
            f"B8-full-negative-v1|{query['sample_id']}|{target['sample_id']}".encode()
        ).hexdigest()
        output = review_root / f"negative-{number:04d}.jpg"
        try:
            digest = _contact_sheet(query, target, output, number)
            failure = ""
        except Exception as error:
            digest = ""
            failure = repr(error)
            output.unlink(missing_ok=True)
        negative_manifest_rows.append({
            "pair_id": pair_id,
            "contact_sheet": str(output.relative_to(RUN)) if digest else "",
            "contact_sheet_sha256": digest,
            "render_failure": failure,
            "visual_decision": "",
            "reason": "",
        })
        negative_answer_rows.append({
            "pair_id": pair_id,
            "kind": kind,
            "query_id": query["sample_id"],
            "target_id": target["sample_id"],
            "query_ancestor": query["ancestor_id"],
            "target_ancestor": target["ancestor_id"],
            "target_split": target["split"],
            "target_role": target["role"],
        })
        if number % 100 == 0:
            guard_resources()
    with (review_root / "negative-controls.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "pair_id", "contact_sheet", "contact_sheet_sha256",
                "render_failure", "visual_decision", "reason",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(negative_manifest_rows)
    negative_answer_path = RUN / "truth-private/negative-answer-key.json"
    write_json(negative_answer_path, {"pairs": negative_answer_rows})
    negative_answer_path.chmod(0o600)

    old_b7 = json.loads((B7 / "replay-v2/screen-controls.json").read_text())
    regression = b7_regression_audit(n3, current, qualifications, old_b7)
    result = {
        "run_id": RUN_ID,
        "commit": (STAGE_ROOT / "commit").read_text().strip(),
        "config_sha256": pre_run["config_sha256"],
        "pre_run_sha256": sha(RUN / "pre-run.json"),
        "status": "full_library_rebuilt_and_replayed",
        "started_unix_seconds": started,
        "elapsed_seconds": time.monotonic() - started,
        "detector_scores_computed": False,
        "weights_updated": False,
        "training_started": False,
        "frozen_asset_sha256": asset_hashes,
        "library_denominators": denominators,
        "signature_coverage": {
            "n3_rows": len(queries),
            "n3_first_window_valid": sum(row["first_window_hashes"] is not None for row in queries),
            "n3_multitime_valid": sum(
                len(row["multitime_hashes"]) >= 3
                and len(row["multitime_hashes"]) == len(row["multitime_pts"])
                for row in queries
            ),
            "current_rows": len(targets),
            "current_first_window_valid": sum(row["first_window_hashes"] is not None for row in targets),
            "current_multitime_valid": sum(
                len(row["multitime_hashes"]) >= 3
                and len(row["multitime_hashes"]) == len(row["multitime_pts"])
                for row in targets
            ),
            "decode_failures": decode_failures,
            "short_clip_n3": sum(row["duration_short_clip"] for row in queries),
            "short_clip_current": sum(row["duration_short_clip"] for row in targets),
        },
        "candidate_routes": {
            name: {"pairs": len(pairs), "sha256": union_digest[name]}
            for name, pairs in candidate_routes.items()
        },
        "candidate_union_pairs": len(main_union),
        "expected_embedding_top50_pairs": 978000,
        "candidate_pairs_by_split_route": {
            f"{split}/{route}": count
            for (split, route), count in candidate_counts.items()
        },
        "legacy_21050_overlap_and_new_candidates": {
            f"{split}/{kind}": count for (split, kind), count in overlap_counts.items()
        },
        "strict_multitime_detected": sum(row["strict_multitime_detected"] for row in report_pairs),
        "strict_multitime_unavailable": sum(
            not row["strict_multitime_evaluable"] for row in report_pairs
        ),
        "independent_route_rebuild": {
            "passed": True,
            "candidate_verifier_sha256": sha(
                Path(__file__).resolve().with_name("b8_full_screen_verify.py")
            ),
            "signature_sha256": {
                "n3": sha(RUN / "n3-signatures.jsonl"),
                "current": sha(RUN / "current-signatures.jsonl"),
            },
            "candidate_pairs_sha256": sha(write_rows),
        },
        "new_substantive_candidate_count": len(substantial),
        "blind_review_sheet_count": sum(bool(row["contact_sheet_sha256"]) for row in review_sheet_rows),
        "blind_review_render_failures": sum(bool(row["render_failure"]) for row in review_sheet_rows),
        "blind_review_manifest": "full-blind-review/blind-review.csv",
        "blind_review_answer_key_sha256": sha(answer_path),
        "negative_control_samples": {
            "candidate_union_hard_negative": len(hard_negative_indices),
            "candidate_union_external_negative": len(external_negative_indices),
            "hard_negative_pool_size": len(candidate_pair_indices - excluded_pair_indices),
            "external_negative_pool_size": (
                len(queries) * len(targets)
                - len(candidate_pair_indices | excluded_pair_indices)
            ),
            "blind_review_manifest": "full-blind-review/negative-controls.csv",
            "manifest_sha256": sha(review_root / "negative-controls.csv"),
            "answer_key_sha256": sha(negative_answer_path),
            "contact_sheet_count": sum(
                bool(row["contact_sheet_sha256"]) for row in negative_manifest_rows
            ),
            "contact_sheet_failures": sum(
                bool(row["render_failure"]) for row in negative_manifest_rows
            ),
        },
        "b7_historical_regression": regression,
        "training_exposure_unchanged": True,
        "cloud_free_bytes_after": guard_resources()[0],
        "b8_root_bytes_after": guard_resources()[1],
    }
    write_json(RUN / "full-screen-receipt.json", result)
    print(json.dumps({
        "status": result["status"],
        "candidate_union_pairs": result["candidate_union_pairs"],
        "strict_multitime_detected": result["strict_multitime_detected"],
        "new_substantive_candidate_count": result["new_substantive_candidate_count"],
        "blind_review_sheet_count": result["blind_review_sheet_count"],
        "detector_scores_computed": False,
    }, sort_keys=True))


if __name__ == "__main__":
    pre_run = _preflight()
    RUN.mkdir(parents=True, exist_ok=False)
    write_json(RUN / "pre-run.json", pre_run)
    full_screen()
