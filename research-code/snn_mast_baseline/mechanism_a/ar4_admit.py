"""Read-only admission of the sealed B4-D inputs for A-R4."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np


PROJECT = Path("/root/autodl-tmp/cvpr27")
B4_REL = Path("runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1")
AR4_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
RECEIPT_REL = Path("export-5b63131/evidence/B4_RECEIPT.json")
CONFIG_PATH = Path("research/records/2026-12-04-snn-propagation/mechanism-a/AR4_CONFIG_20261217.json")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def weight_list_sha256(entries):
    return hashlib.sha256("".join(entries).encode()).hexdigest()


def panel_positions_in_sorted_rows(sorted_global_indices, global_layout):
    rows = np.asarray(sorted_global_indices, dtype=np.int64)
    layout = np.asarray(global_layout, dtype=np.int64)
    require(rows.ndim == 1 and np.all(np.diff(rows) > 0), "Development rows are not sorted unique")
    positions = np.searchsorted(rows, layout)
    require(
        np.all(positions < len(rows)) and np.array_equal(rows[positions], layout),
        "Panel rows are absent from the admitted development order",
    )
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--config", type=Path, default=PROJECT / CONFIG_PATH)
    args = parser.parse_args()
    project = args.project.resolve()
    config = read_json(args.config)
    b4root = project / B4_REL
    output = project / AR4_REL
    require(output.is_dir() and (output / "snapshot").is_dir()
            and (output / "config.json").is_file(),
            f"A-R4 immutable snapshot/config directory is missing: {output}")
    for name in ("input-admission.json", "cells", "queue-exit.json", "fit-seal.json", "analysis.json"):
        require(not (output / name).exists(), f"A-R4 run output already exists: {name}")
    require(sha(output / "config.json") == sha(args.config), "Cloud configuration copy differs")

    b4_code = b4root / "research-code" / "snn_mast_baseline" / "optimization_b"
    require(b4_code.is_dir(), f"B4 frozen source directory absent: {b4_code}")
    sys.path.insert(0, str(b4_code.resolve()))
    sys.path.insert(1, str((b4root / "frozen-trainer").resolve()))
    import numpy as np
    import torch
    from b3_train import old_config
    from b4_protocol import context, inputs, schedule

    cfg, run_key = context(b4root, reserve=0)
    free_bytes = shutil.disk_usage(project).free
    reserved_bytes = cfg["minimum_free_bytes"] + cfg["a_reserve_bytes"] + cfg["b_allowance_bytes"]
    require(free_bytes >= reserved_bytes, f"Insufficient disk headroom: {free_bytes} < {reserved_bytes}")
    require(config["cloud_run"] == str(AR4_REL), "AR4 run identity")
    require(cfg["steps"] == config["steps"] == 612 and cfg["visits"] == config["visits"] == 38560,
            "B4 D training budget")
    require(
        cfg["seeds"] == config["seeds"]
        and cfg["arms"] == config["arms"]
        and cfg["train_to_test"] == [
            ["HunyuanVideo", "Wan2.1"],
            ["Wan2.1", "HunyuanVideo"],
        ],
        "B4 model matrix and cross-generator directions",
    )
    require(cfg["primary_panel"] == config["primary_panel"] == 989
            and cfg["sensitivity_panel"] == config["sensitivity_panel"] == 993,
            "B4 panel identity")

    b4_config_path = b4root / "research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json"
    b4_contract_path = b4root / "research/records/2026-12-04-snn-propagation/optimization-b/B4_CONTRACT.json"
    b4_receipt_path = b4root / RECEIPT_REL
    require(sha(b4_config_path) == config["b4_config_sha256"], "B4 configuration SHA-256")
    require(sha(b4_contract_path) == config["b4_contract_sha256"], "B4 contract SHA-256")
    require(sha(b4_receipt_path) == config["b4_receipt_sha256"], "Archived B4 receipt SHA-256")
    receipt = read_json(b4_receipt_path)
    require(receipt["run"] == cfg["run"] and receipt["config_sha256"] == sha(b4_config_path),
            "B4 receipt identity")
    require(receipt["training_commit"] == config["b4_training_commit"], "B4 training commit")

    dependencies_path = b4root / "dependencies.sha256"
    require(sha(dependencies_path) == receipt["cloud_sha256"]["dependencies.sha256"],
            "B4 dependency manifest identity")
    dependency_entries = {}
    for line in dependencies_path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        dependency_entries[name.lstrip("*")] = digest
    trainer = b4root / "frozen-trainer"
    trainer_entries = {
        name.split("/frozen-trainer/", 1)[1]: digest
        for name, digest in dependency_entries.items()
        if "/frozen-trainer/" in name
    }
    trainer_files = sorted(trainer_entries)
    require(trainer_files, "B4 frozen trainer files absent from dependency manifest")
    trainer_hashes = {}
    for name in trainer_files:
        path = trainer / name
        require(path.is_file() and sha(path) == trainer_entries[name],
                f"B4 trainer source mismatch: {name}")
        trainer_hashes[name] = sha(path)

    recipe = old_config(b4root, cfg)
    recipe_path = trainer / "OVERNIGHT_TRAIN_CONFIG_20261213.json"
    require(sha(recipe_path) == cfg["train_config_sha256"], "B4 frozen training recipe")

    frozen, indices, layouts, panel_receipts = inputs(b4root, cfg)
    dense_path = project / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
    require(sha(dense_path) == config["dense_sha256"], "Frozen dense cache SHA-256")
    rows = frozen["rows"]
    require(frozen["residual"].shape == (4597, 8, 7, 14, 14)
            and frozen["residual"].dtype == torch.float32
            and bool(torch.isfinite(frozen["residual"]).all())
            and frozen["source"]["exact_grid"], "B4 dense input contract")
    require(frozen["source"]["xclip_weight_sha256"] == cfg["xclip_sha256"],
            "B4 source/cache identity")
    for key in ("ancestor_id", "sample_id"):
        split_sets = [
            {rows[i][key] for i in indices[name].tolist()}
            for name in ("train", "calibration", "development_test")
        ]
        require(sum(map(len, split_sets)) == len(set.union(*split_sets)),
                f"B4 split crossover: {key}")
    cal_indices = np.asarray(indices["calibration"], dtype=np.int64)
    require(len(cal_indices) == 400
            and all(rows[i]["archive_role"] == "real" and rows[i]["label"] == 0
                    for i in cal_indices.tolist()),
            "B4 independent real calibration rows")

    panel_records = {}
    development_indices_993 = np.sort(
        np.asarray(layouts["993"], dtype=np.int64).ravel()
    )
    for panel_name in ("989", "993"):
        panel_cfg = config["panel_indices"][panel_name]
        path = project / "runs/snn_ab_20261213_v1/checks/b_readout_panels_20261213_v1" / panel_cfg["file"]
        index = np.load(path, allow_pickle=False)
        require(sha(path) == panel_cfg["sha256"] and index.dtype == np.int64
                and index.shape == (panel_cfg["rows"],) and np.all(np.diff(index) > 0),
                f"Panel index file: {panel_name}")
        ordered_digest = hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()
        require(ordered_digest == panel_cfg["little_endian_i64_sha256"],
                f"Panel ordered row digest: {panel_name}")
        layout = np.asarray(layouts[panel_name], dtype=np.int64)
        require(layout.shape == (3, int(panel_name)), f"Panel layout shape: {panel_name}")
        layout_positions_993 = panel_positions_in_sorted_rows(
            development_indices_993, layout
        )
        for group_pos in range(layout.shape[1]):
            group_rows = [rows[int(index0)] for index0 in layout[:, group_pos]]
            require([row["archive_role"] for row in group_rows] == list(ROLES)
                    and len({row["ancestor_id"] for row in group_rows}) == 1
                    and all(row["split"] == "development_test" for row in group_rows)
                    and [row["label"] for row in group_rows] == [0, 1, 1],
                    f"Panel triplet identity {panel_name}/{group_pos}")
        panel_records[panel_name] = {
            "file_sha256": sha(path),
            "ordered_indices_le_i64_sha256": ordered_digest,
            "rows": int(panel_cfg["rows"]),
            "ancestors": int(panel_name),
            "layout": layout.tolist(),
            "layout_positions_in_development_993": layout_positions_993.tolist(),
        }

    selected_dev_indices = {
        panel_name: np.asarray(layouts[panel_name], dtype=np.int64).ravel()
        for panel_name in ("989", "993")
    }
    source_hash_audit = {}
    for field in ("expected_sha256", "original_sha256", "sha256"):
        split_rows = {
            "train": [rows[i] for i in indices["train"].tolist()],
            "calibration": [rows[i] for i in cal_indices.tolist()],
            "panel989": [rows[i] for i in selected_dev_indices["989"].tolist()],
            "panel993": [rows[i] for i in selected_dev_indices["993"].tolist()],
        }
        digest_sets = {
            name: {row[field] for row in items if row.get(field)}
            for name, items in split_rows.items()
        }
        pairwise = {}
        for left, right in (
            ("train", "calibration"),
            ("train", "panel989"),
            ("train", "panel993"),
            ("calibration", "panel989"),
            ("calibration", "panel993"),
        ):
            shared = digest_sets[left] & digest_sets[right]
            pairwise[f"{left}_vs_{right}"] = {
                "shared_hashes": len(shared),
                "left_rows": sum(
                    1 for row in split_rows[left] if row.get(field) in shared
                ),
                "right_rows": sum(
                    1 for row in split_rows[right] if row.get(field) in shared
                ),
            }
            require(not shared, f"Input media hash crosses used split: {field}/{left}/{right}")

        unselected_dev = [
            rows[i] for i in indices["development_test"].tolist()
            if int(i) not in set(map(int, selected_dev_indices["993"]))
        ]
        train_digests = digest_sets["train"]
        unselected_digests = {
            row[field] for row in unselected_dev if row.get(field)
        }
        shared_unselected = train_digests & unselected_digests
        unselected_collisions = []
        for digest in sorted(shared_unselected):
            train_rows = [row for row in split_rows["train"] if row.get(field) == digest]
            dev_rows = [row for row in unselected_dev if row.get(field) == digest]
            all_rows = train_rows + dev_rows
            verified = all(
                Path(row["path"]).is_file() and sha(row["path"]) == digest
                for row in all_rows
            )
            require(verified, f"Unselected development duplicate failed byte check: {field}")
            unselected_collisions.append({
                "sha256": digest,
                "training_rows": len(train_rows),
                "unselected_development_rows": len(dev_rows),
                "training_ancestors": len({row["ancestor_id"] for row in train_rows}),
                "unselected_development_ancestors":
                    len({row["ancestor_id"] for row in dev_rows}),
                "excluded_from_panel_989_and_993": all(
                    row["ancestor_id"] not in {
                        rows[int(index)]["ancestor_id"]
                        for index in selected_dev_indices["993"]
                    }
                    for row in dev_rows
                ),
                "all_media_bytes_match_sha256": True,
            })
            require(unselected_collisions[-1]["excluded_from_panel_989_and_993"],
                    "Training media duplicate appears in a frozen evaluation panel")

        source_hash_audit[field] = {
            "used_split_pairwise": pairwise,
            "unselected_development_train_hash_overlap": {
                "shared_hashes": len(shared_unselected),
                "training_rows": sum(item["training_rows"] for item in unselected_collisions),
                "unselected_development_rows": sum(
                    item["unselected_development_rows"] for item in unselected_collisions
                ),
                "byte_verified_collisions": unselected_collisions,
            },
        }

    source_hash_audit["used_panel_exact_byte_uniqueness"] = {}
    for panel_name in ("989", "993"):
        panel_rows = [rows[int(i)] for i in selected_dev_indices[panel_name].tolist()]
        by_digest = {}
        for row in panel_rows:
            digest = row["expected_sha256"]
            entry = by_digest.setdefault(digest, {"ancestors": set(), "roles": set(), "rows": 0})
            entry["ancestors"].add(row["ancestor_id"])
            entry["roles"].add(row["archive_role"])
            entry["rows"] += 1
        across_ancestors = {
            digest: entry for digest, entry in by_digest.items()
            if len(entry["ancestors"]) > 1
        }
        cross_role_within_ancestor = {
            digest: entry for digest, entry in by_digest.items()
            if len(entry["roles"]) > 1
        }
        require(not across_ancestors,
                f"Exact media bytes recur across development ancestors: panel {panel_name}")
        require(not cross_role_within_ancestor,
                f"Exact media bytes recur across roles: panel {panel_name}")
        source_hash_audit["used_panel_exact_byte_uniqueness"][panel_name] = {
            "unique_expected_hashes": len(by_digest),
            "rows": len(panel_rows),
            "cross_ancestor_duplicate_hashes": len(across_ancestors),
            "cross_role_duplicate_hashes": len(cross_role_within_ancestor),
        }

    seed_models = {}
    ordered_checkpoint_hashes = []
    total_cells = 0
    for seed in cfg["seeds"]:
        per_seed = {}
        initial_by_arm = {}
        for source in SOURCES:
            target_role = {"H": "HunyuanVideo", "W": "Wan2.1"}[source]
            expected_train = [
                i for i, row in enumerate(rows)
                if row["split"] == "train" and row["archive_role"] in ("real", target_role)
            ]
            require(len(expected_train) == 798
                    and sum(rows[i]["archive_role"] == "real" for i in expected_train) == 399
                    and sum(rows[i]["archive_role"] == target_role for i in expected_train) == 399,
                    f"Single-source training pool {source}")
            train_ancestors = {
                role: {rows[i]["ancestor_id"] for i in expected_train if rows[i]["archive_role"] == role}
                for role in ("real", target_role)
            }
            require(len(train_ancestors["real"]) == len(train_ancestors[target_role]) == 399
                    and train_ancestors["real"] == train_ancestors[target_role],
                    f"Matched single-source training ancestry {source}")

            for arm in ARMS:
                name = f"{seed}-{source}-{arm}-D"
                model_dir = b4root / "models" / name
                complete_path = model_dir / "complete.json"
                schedule_path = model_dir / "schedule.json"
                checkpoint_path = model_dir / "latest.pt"
                score_path = model_dir / "scores.npz"
                require(complete_path.is_file() and schedule_path.is_file()
                        and checkpoint_path.is_file() and score_path.is_file(),
                        f"B4 D files absent: {name}")
                complete = read_json(complete_path)
                saved_schedule = read_json(schedule_path)
                b4_meta = receipt["models"].get(name)
                require(b4_meta is not None and sha(complete_path) == b4_meta["receipt_sha256"],
                        f"B4 endpoint receipt seal: {name}")
                require(all(complete[k] == v for k, v in b4_meta.items() if k in complete)
                        and all(k in b4_meta for k in complete),
                        f"B4 endpoint receipt body: {name}")
                require(sha(checkpoint_path) == complete["checkpoint_sha256"] == b4_meta["checkpoint_sha256"]
                        and sha(score_path) == complete["scores_sha256"] == b4_meta["scores_sha256"],
                        f"B4 checkpoint/score seal: {name}")
                require((complete["seed"], complete["direction"], complete["arm"], complete["regime"])
                        == (seed, source, arm, "D")
                        and complete["steps"] == 612 and complete["visits"] == 38560
                        and complete["short_visits"] == 0 and complete["view_order"] == "original-only"
                        and complete["prediction_max_abs_delta"] == 0
                        and complete["threshold_changes"] == 0,
                        f"B4 D completion contract: {name}")
                require(complete["backend"] == cfg["backends"][arm], f"B4 activation backend: {name}")

                batches, view_flags, lrs, plan = schedule(cfg, recipe, rows, seed, source)
                plan.update(short_by_row={}, short_by_role={role: 0 for role in plan["short_by_role"]})
                for field in ("order", "view_order", "lr", "short_sha256"):
                    expected_value = {
                        "order": plan["order_sha256"],
                        "view_order": "original-only",
                        "lr": plan["lr_sha256"],
                        "short_sha256": saved_schedule["short_sha256"],
                    }[field]
                    require(saved_schedule[field] == expected_value, f"B4 schedule identity {name}/{field}")
                require(saved_schedule["visits_by_row"] ==
                        {str(i): n for i, n in plan["visits_by_row"].items()}
                        and saved_schedule["visits_by_role"] == plan["visits_by_role"]
                        and saved_schedule["short_by_row"] == {}
                        and all(v == 0 for v in saved_schedule["short_by_role"].values()),
                        f"B4 actual visit schedule {name}")
                visit_count = sum(saved_schedule["visits_by_row"].values())
                require(visit_count == 38560
                        and set(map(int, saved_schedule["visits_by_row"])) == set(expected_train),
                        f"B4 training row visit coverage {name}")
                require(all(rows[int(i)]["split"] == "train"
                            and rows[int(i)]["archive_role"] in ("real", target_role)
                            and rows[int(i)]["label"] == int(rows[int(i)]["archive_role"] != "real")
                            for i in saved_schedule["visits_by_row"]),
                        f"B4 training row labels/source {name}")

                checkpoint_state = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                require(
                    checkpoint_state["step"] == 612
                    and checkpoint_state["visits"] == 38560
                    and checkpoint_state["identity"]["seed"] == seed
                    and checkpoint_state["identity"]["direction"] == source
                    and checkpoint_state["identity"]["arm"] == arm
                    and checkpoint_state["identity"]["regime"] == "D",
                    f"B4 checkpoint endpoint metadata: {name}",
                )
                del checkpoint_state

                invocations_path = b4root / "logs" / f"train-{name}.json"
                invocations = read_json(invocations_path)["invocations"]
                require(
                    invocations
                    and all(item["exit_code"] == 0 and item["gpu_uuid"] for item in invocations),
                    f"B4 successful training invocation receipt: {name}",
                )
                initial_by_arm.setdefault(arm, set()).add(complete["initial_sha256"])
                ordered_checkpoint_hashes.append(complete["checkpoint_sha256"])
                per_seed[f"{source}/{arm}"] = {
                    "name": name,
                    "train_indices": sorted(expected_train),
                    "visit_total": int(visit_count),
                    "visits_by_row": saved_schedule["visits_by_row"],
                    "checkpoint_sha256": complete["checkpoint_sha256"],
                    "scores_sha256": complete["scores_sha256"],
                    "complete_sha256": sha(complete_path),
                    "schedule_sha256": sha(schedule_path),
                    "backend": complete["backend"],
                    "short_visits": int(complete["short_visits"]),
                    "checkpoint_step": 612,
                    "checkpoint_visits": 38560,
                    "training_invocation_count": len(invocations),
                    "training_invocations_all_succeeded": True,
                }
                total_cells += 1
        require(all(len(v) == 1 for v in initial_by_arm.values()),
                f"Shared B4 initialization across source directions: seed {seed}")
        seed_models[str(seed)] = per_seed

    require(total_cells == 56, "Expected exactly 56 B4 D models")
    ordered_weights = weight_list_sha256(ordered_checkpoint_hashes)
    require(ordered_weights == config["ordered_b4_d_weights_sha256"],
            "Ordered B4 D weight hash")
    (output / "cells").mkdir()
    admission = {
        "status": "passed",
        "project": str(project),
        "b4_run": str(B4_REL),
        "b4_commit": run_key["commit"],
        "b4_config_sha256": run_key["config_sha256"],
        "b4_contract_sha256": sha(b4_contract_path),
        "b4_receipt_sha256": sha(b4_receipt_path),
        "b4_dependencies_sha256": sha(dependencies_path),
        "b4_trainer_file_sha256": trainer_hashes,
        "b4_recipe_sha256": sha(recipe_path),
        "dense_sha256": sha(dense_path),
        "shared_helper_sha256": sha(project / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"),
        "ordered_b4_d_weights_sha256": ordered_weights,
        "model_count": total_cells,
        "seeds": cfg["seeds"],
        "sources": list(SOURCES),
        "arms": list(ARMS),
        "regime": "D",
        "steps": int(cfg["steps"]),
        "visits_per_endpoint": int(cfg["visits"]),
        "total_train_rows_per_endpoint": 798,
        "train_role_rows": 399,
        "calibration_indices": cal_indices.tolist(),
        "development_indices_993": development_indices_993.tolist(),
        "panels": panel_records,
        "source_hash_audit": source_hash_audit,
        "models": seed_models,
        "free_bytes_at_admission": int(free_bytes),
        "minimum_required_bytes": int(reserved_bytes),
        "view": "original",
        "semantic_head": "not_loaded",
        "old_918_step_endpoint_used": False,
    }
    path = output / "input-admission.json"
    path.write_text(json.dumps(admission, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps({
        "status": "passed",
        "output": str(path),
        "output_sha256": sha(path),
        "models": total_cells,
        "ordered_b4_d_weights_sha256": ordered_weights,
        "dense_sha256": sha(dense_path),
        "free_bytes": int(free_bytes),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
