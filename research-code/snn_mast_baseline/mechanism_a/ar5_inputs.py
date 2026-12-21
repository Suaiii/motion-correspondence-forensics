"""Bind B4 D inputs and build compact, restartable A-R5 position fields."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch


RECORD = Path("research/records/2026-12-04-snn-propagation")
ROUND = RECORD / "joint-ab/ar5-b9"
B4 = Path("runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
EDITOR = Path(__file__).resolve().parents[3]
FROZEN = "frozen-extractor" if os.getenv("AR5_EXTRACTOR") == "1" else "frozen-trainer"
sys.path[0:0] = [str((B4 / name).resolve()) for name in
                 ("research-code/snn_mast_baseline/optimization_b", FROZEN)]

from b3_data import DOCS, atomic, report, tensor_sha
from b4_protocol import context, inputs
from readout import read_json, require, sha
from ar5_transport import CELLS, FIRST, IDENTITY, STEPS, fields


def load_contract(root):
    config_path = EDITOR / RECORD / "mechanism-a/AR5_CONFIG_20261221.json"
    config = read_json(config_path)
    require(root.resolve() == Path(config["run"]).resolve(), "Unexpected A-R5 run path")
    require(shutil.disk_usage(root).free >= config["min_free_bytes"],
            "Insufficient shared disk headroom. Stop and report.")
    receipt = read_json(root / "snapshot.json")
    require(sha(config_path) == receipt["config_sha256"], "A-R5 configuration seal")
    protocol_path = EDITOR / ROUND / "ROUND.json"
    reference_path = EDITOR / ROUND / "B4_D_REFERENCE.json"
    handoff_path = EDITOR / RECORD / "joint-ab/ROUND_TRANSFER_20261215.json"
    for path, field in ((protocol_path, "round_sha256"), (handoff_path, "handoff_sha256")):
        require(sha(path) == config[field], f"Total-control contract hash: {path.name}")
    protocol = read_json(protocol_path)
    require(sha(reference_path) == protocol["reference_sha256"], "D reference hash")
    reference = read_json(reference_path)
    shared = read_json(handoff_path)["read_only"]
    require(sha(B4 / DOCS / "B4_CONFIG.json") == shared["b4_config_sha256"], "B4 config hash")
    cfg, b4key = context(B4)
    anchor = Path(shared["b4_archive"])
    require(sha(anchor) == shared["b4_receipt_sha256"] == reference["B4_receipt"], "B4 archive hash")
    archive = read_json(anchor)
    require(archive["training_commit"] == b4key["commit"] and
            sha(B4 / "views.json") == archive["cloud_sha256"]["views.json"] and
            sha(B4 / "dependencies.sha256") == archive["cloud_sha256"]["dependencies.sha256"],
            "B4 source archive seals")
    for key in ("steps", "visits", "micro_batch"):
        target = {"steps": "updates", "visits": "visits", "micro_batch": "microbatch"}[key]
        require(cfg[key] == protocol[target], f"B4 training contract {key}")
    recipe_path = B4 / "frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json"
    require(sha(recipe_path) == cfg["train_config_sha256"], "B4 training recipe hash")
    return config, protocol, reference, shared, cfg, read_json(recipe_path), receipt


def inventory(shared, cfg):
    from audit_inputs import QUALIFICATION

    frozen, parts, layouts, panel = inputs(B4, cfg)
    rows = frozen["rows"]
    require(panel == cfg["source_index"], "Panel digest mismatch")
    selected = {"train": np.sort(parts["train"]), "calibration": np.sort(parts["calibration"]),
                "development_test": np.sort(layouts["993"].ravel())}
    require(list(map(len, selected.values())) == [1197, 400, 2979], "Selected denominators")
    require(sha(QUALIFICATION) == cfg["qualification_sha256"], "Qualification hash")
    qualification = {}
    with QUALIFICATION.open() as stream:
        for row in map(json.loads, stream):
            if row["eligible"]:
                require(row["sample_id"] not in qualification, "Duplicate qualified sample ID")
                qualification[row["sample_id"]] = row
    entries = read_json(B4 / "views.json")["rows"]
    views = {entry["row"]: entry for entry in entries}
    union = set(np.concatenate(list(selected.values())).tolist())
    require(len(entries) == len(views) == len(union) == 4576 and set(views) == union, "B4 views coverage")
    for size, layout in layouts.items():
        contract = shared["source_index"][size]
        index_path = Path(shared["panel_path"]) / contract["file"]
        indices = np.load(index_path, allow_pickle=False)
        require(sha(index_path) == contract["sha256"] and np.array_equal(indices, np.sort(layout.ravel())),
                f"B4 panel index {size}")
        require(hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() == contract["le_i64"],
                f"B4 panel row digest {size}")
    require(set(layouts["989"].ravel()) <= set(layouts["993"].ravel()), "Panels are not nested")
    identities = [set() for _ in range(4)]
    counts = {}
    for split, indices in selected.items():
        split_rows = [rows[i] for i in indices]
        for previous, key in zip(identities, ("sample_id", "ancestor_id", "expected_sha256", "original_sha256"),
                                 strict=True):
            values = {row[key] for row in split_rows}
            require(not (values & previous), f"Cross-split {key}: {split}")
            previous.update(values)
        counts[split] = dict(Counter(row["archive_role"] for row in split_rows))
        n = len(indices) if split == "calibration" else len(indices) // 3
        require(counts[split] == {role: n for role in (ROLES[:1] if split == "calibration" else ROLES)},
                f"Role/row count drift {split}")
    require(len(identities[0]) == 4576 and len(identities[1]) == 1792, "Ancestor/sample cardinality")
    for i in sorted(union):
        row, view = rows[i], views[i]
        audited = qualification[row["sample_id"]]
        require(all(audited.get(key) == value for key, value in row.items()), f"Native ledger row {i}")
        expected = dict(sample_id=row["sample_id"], ancestor_id=row["ancestor_id"], split=row["split"],
                        role=row["archive_role"], label=int(row["archive_role"] != "real"),
                        media_sha256=row["expected_sha256"], native_pts=row["dense_pts"],
                        window_start_pts=row["window_start_pts"], time_base=row["stream"]["time_base"])
        require(row["label"] == expected["label"] and all(view[k] == v for k, v in expected.items()),
                f"B4 view identity row {i}")
    return frozen, selected, layouts, qualification, views, counts


def source_modules(config):
    from b4_views import index
    from audit_native_windows import audit
    from cache_native_pairs import interpolate_grid, normalize_pixels

    manifest = {}
    for line in (B4 / "dependencies.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[Path(name.lstrip("*")).resolve()] = digest
    sources = {}
    for module in (index, audit, interpolate_grid, normalize_pixels):
        import inspect
        path = Path(inspect.getfile(module))
        digest = sha(path)
        expected = config["b4_views_source_sha256"] if module is index else manifest.get(path.resolve())
        require(expected == digest, f"B4 dependency source hash: {path.name}")
        sources[path.name] = digest
    return audit, interpolate_grid, normalize_pixels, sources


def prepare(root, phase):
    started = perf_counter()
    config, _, _, shared, cfg, _, receipt = load_contract(root)
    _, selected, _, qualification, views, counts = inventory(shared, cfg)
    audit, interpolate_grid, normalize_pixels, sources = source_modules(config)
    directory = root / phase
    directory.mkdir(exist_ok=True)
    indices = selected["train"] if phase == "train" else np.r_[selected["calibration"], selected["development_test"]]
    identity = dict(commit=receipt["commit"], config_sha256=receipt["config_sha256"], phase=phase,
                    views_sha256=sha(B4 / "views.json"), sources=sources)
    stats = []
    bundles = []
    shards = config["cpu_shard_rows"]

    def one(i):
        begin = perf_counter()
        view = views[i]
        live = audit(qualification[view["sample_id"]])
        audited = qualification[view["sample_id"]]
        fields_to_match = ("dense_pts", "dense_ordinals", "dense_decoded_sha256",
                           "sparse_repeat_map", "window_start_pts")
        require(live["eligible"] and all(live[k] == audited[k] for k in fields_to_match) and
                live["stream"]["time_base"] == view["time_base"],
                f"Native media bytes or timeline mismatch at global row {i}: {live.get('reason')}")
        pixels = interpolate_grid(live)
        rgb = normalize_pixels(pixels)
        require(pixels[0].shape[0] == view["square_edge"] and
                tuple(rgb.shape) == (8, 3, 224, 224) and tensor_sha(rgb) == view["original_rgb_sha256"],
                f"B4 exact original RGB mismatch at global row {i}")
        source_seconds = perf_counter() - begin
        positions, diagnostics = fields(rgb.numpy(), view["sample_id"], config["matcher"])
        return positions, dict(row=int(i), role=view["role"], split=view["split"], **diagnostics,
                               source_seconds=source_seconds, match_seconds=perf_counter() - begin - source_seconds)

    with ThreadPoolExecutor(max_workers=config["cpu_workers"]) as pool:
        for start in range(0, len(indices), shards):
            chunk = indices[start:start + shards]
            seal = directory / f"{start:04d}.json"
            cache = seal.with_suffix(".npz")
            if seal.exists():
                metadata = read_json(seal)
                require(metadata["identity"] == identity and metadata["rows"] == chunk.tolist() and
                        sha(cache) == metadata["cache_sha256"], f"Broken field shard {seal.name}")
            else:
                computed, summaries = zip(*pool.map(one, chunk), strict=True)
                data = {k: np.stack([x[k] for x in computed]) for k in computed[0]}
                atomic(cache, lambda stream: np.savez_compressed(stream, rows=chunk, **data))
                metadata = dict(identity=identity, rows=chunk.tolist(), stats=summaries, cache_sha256=sha(cache))
                report(seal, metadata)
            require([entry["row"] for entry in metadata["stats"]] == chunk.tolist(), "Motion stats row order")
            stats.extend(metadata["stats"])
            bundles.append(cache)
            print(phase, start + len(chunk), "/", len(indices), flush=True)
    arrays = {name: [] for name in ("rows", "aligned", "sham", "valid")}
    for cache in bundles:
        with np.load(cache, allow_pickle=False) as data:
            for name in arrays:
                arrays[name].append(data[name])
    arrays = {name: np.concatenate(values) for name, values in arrays.items()}
    require(np.array_equal(arrays["rows"], indices)
            and arrays["aligned"].shape == (len(indices), STEPS - FIRST, CELLS)
            and np.all((arrays["aligned"] == IDENTITY) | arrays["valid"]), "Field identity")
    target = directory / "fields.npz"
    atomic(target, lambda stream: np.savez_compressed(stream, **arrays))
    report(directory / "per-row.json", stats)
    aggregates = {}
    for role in ROLES:
        group = [item for item in stats if item["role"] == role]
        totals = {key: sum(item[key] for item in group) for key in
                  ("moved", "reliable", "sham_changed", "static_suspect", "cycle_mismatch")}
        opportunities = len(group) * (STEPS - FIRST) * CELLS
        aggregates[role] = dict(rows=len(group), opportunities=opportunities, **totals,
                                coverage=totals["moved"] / opportunities,
                                sham_success=totals["sham_changed"] / max(1, totals["moved"]),
                                sham_unmodified=totals["moved"] - totals["sham_changed"])
        for key in ("raw_mae", "raw_rgb_mae", "mean_displacement", "match_residual"):
            values = [item[key] for item in group if item[key] is not None]
            aggregates[role][key] = float(np.mean(values)) if values else None
    report(directory / "complete.json", dict(
        identity=identity, selected_counts=counts, field_sha256=sha(target),
        stats_sha256=sha(directory / "per-row.json"), aggregates=aggregates,
        source_seconds=sum(item["source_seconds"] for item in stats),
        match_seconds=sum(item["match_seconds"] for item in stats),
        wall_seconds=perf_counter() - started, free_bytes=shutil.disk_usage(root).free,
        passes_coverage=(all(x["coverage"] >= .01 for x in aggregates.values()) if phase == "train" else None)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    require(FROZEN == "frozen-extractor" and sys.argv[2] in ("train", "evaluation"), "B4 extractor mode")
    prepare(Path(sys.argv[1]), sys.argv[2])
