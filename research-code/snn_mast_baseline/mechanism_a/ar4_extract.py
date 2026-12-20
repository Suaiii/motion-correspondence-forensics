"""Read one sealed B4-D model and emit raw O logits plus the same-pass gate maps."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid
from time import perf_counter


PROJECT = Path("/root/autodl-tmp/cvpr27")
AR4_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
B4_REL = Path("runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1")
DENSE_REL = Path("runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt")
SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
FROZEN_TRAINER = "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1/frozen-trainer"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def stream_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_receipt(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.partial")
    temp.write_text(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def partition_batches(partitions, batch_size):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for partition in partitions:
        for start in range(0, len(partition), batch_size):
            yield partition[start:start + batch_size]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--project", type=Path, default=PROJECT)
    args = parser.parse_args()
    started = perf_counter()
    project = args.project.resolve()
    ar4 = project / AR4_REL
    b4 = project / B4_REL
    identity = f"{args.seed}-{args.source}-{args.arm}-D"
    output = ar4 / "cells" / f"{identity}.npz"
    receipt_path = output.with_suffix(".json")
    require(ar4.is_dir() and not output.exists() and not receipt_path.exists(),
            f"A-R4 cell path missing or already occupied: {identity}")

    sys.path.insert(0, str((ar4 / "snapshot" / "b4-code").resolve()))
    sys.path.insert(1, str((ar4 / "snapshot" / "frozen-trainer").resolve()))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import numpy as np
    import torch
    from b3_train import new_model, old_config
    from b4_protocol import context, inputs, schedule

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")

    cfg, run_key = context(b4, reserve=0)
    admission = read_json(ar4 / "input-admission.json")
    require(admission["status"] == "passed"
            and admission["b4_commit"] == run_key["commit"]
            and admission["b4_config_sha256"] == run_key["config_sha256"],
            "A-R4 admission identity")
    require(args.seed in cfg["seeds"] and args.seed in admission["seeds"]
            and args.source in SOURCES
            and args.arm in cfg["arms"], "Unregistered B4 model cell")
    cell_key = f"{args.source}/{args.arm}"
    cell = admission["models"][str(args.seed)][cell_key]
    model_name = cell["name"]
    model_dir = b4 / "models" / model_name
    complete_path = model_dir / "complete.json"
    checkpoint_path = model_dir / "latest.pt"
    score_path = model_dir / "scores.npz"
    require(sha(complete_path) == cell["complete_sha256"]
            and sha(checkpoint_path) == cell["checkpoint_sha256"]
            and sha(score_path) == cell["scores_sha256"],
            f"Sealed B4 D artifacts changed: {model_name}")

    dense_path = project / DENSE_REL
    require(sha(dense_path) == admission["dense_sha256"],
            "Frozen dense cache changed after admission")
    frozen, indices, layouts, _ = inputs(b4, cfg)
    require(sha(dense_path) == cfg["cache_sha256"], "B4 cache SHA/config identity")
    rows = frozen["rows"]
    schedule_path = model_dir / "schedule.json"
    saved_schedule = read_json(schedule_path)
    require(sha(schedule_path) == cell["schedule_sha256"],
            f"B4 schedule changed: {model_name}")
    train_indices = np.asarray(cell["train_indices"], dtype=np.int64)
    require(len(train_indices) == 798
            and set(map(int, train_indices)) == set(map(int, cell["visits_by_row"]))
            and sum(map(int, cell["visits_by_row"].values())) == 38560,
            f"Admitted B4 training rows differ: {model_name}")
    labels_all = np.asarray([row["label"] for row in rows], dtype=np.int64)
    target_role = {"H": "HunyuanVideo", "W": "Wan2.1"}[args.source]
    require(sum(labels_all[train_indices] == 0) == 399
            and sum(labels_all[train_indices] == 1) == 399
            and set(np.unique(labels_all[train_indices])) == {0, 1},
            f"B4 single-source labels differ: {model_name}")
    require(all(rows[i]["split"] == "train"
                and rows[i]["archive_role"] in ("real", target_role)
                and rows[i]["label"] == int(rows[i]["archive_role"] != "real")
                for i in train_indices.tolist()),
            f"B4 training lineage/role differs: {model_name}")

    panel_dev = np.sort(np.asarray(layouts["993"], dtype=np.int64).ravel())
    cal_indices = np.asarray(indices["calibration"], dtype=np.int64)
    require(np.array_equal(panel_dev, np.asarray(admission["development_indices_993"], dtype=np.int64)),
            "Admitted development row order differs")
    require(np.array_equal(cal_indices, np.asarray(admission["calibration_indices"], dtype=np.int64)),
            "Admitted calibration row order differs")
    cell_indices = np.concatenate((train_indices, cal_indices, panel_dev))
    require(len(np.unique(cell_indices)) == len(cell_indices), "Training/calibration/development row overlap")
    require(all(rows[i]["split"] == "calibration" and rows[i]["label"] == 0
                and rows[i]["archive_role"] == "real" for i in cal_indices.tolist()),
            "Calibration is not independent real video")

    data_cpu = frozen["residual"]
    scores = np.load(score_path, allow_pickle=False)
    require(np.array_equal(scores["cal_indices"], cal_indices)
            and np.array_equal(scores["dev_indices"], panel_dev),
            "B4 archived score row order")
    calibration_reference = np.asarray(scores["calibration"])
    dev_reference = np.asarray(scores["original"])
    require(calibration_reference.shape == (400,)
            and dev_reference.shape == panel_dev.shape
            and calibration_reference.dtype == np.float32
            and dev_reference.dtype == np.float32
            and np.isfinite(calibration_reference).all()
            and np.isfinite(dev_reference).all(),
            "B4 archived O score arrays")

    recipe = old_config(b4, cfg)
    model = new_model(cfg, recipe, frozen, args.seed, args.arm)
    state_path = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(state_path["step"] == 612 and state_path["visits"] == 38560
            and state_path["identity"]["seed"] == args.seed
            and state_path["identity"]["direction"] == args.source
            and state_path["identity"]["arm"] == args.arm
            and state_path["identity"]["regime"] == "D",
            f"B4 checkpoint endpoint metadata: {model_name}")
    model.load_state_dict(state_path["model"], strict=True)
    del state_path
    model.eval()
    require(not model.training, "Model eval mode not active")
    buffers_before = {name: stream_sha(value) for name, value in model.named_buffers()}

    logits_parts = []
    gate_parts = []
    gate_stats_max_abs_difference = 0.0
    with torch.inference_mode():
        for batch_indices in partition_batches(
            (train_indices, cal_indices, panel_dev), batch_size=8
        ):
            batch_indices = torch.as_tensor(batch_indices, dtype=torch.long)
            features = data_cpu[batch_indices]
            temporal, observed = model.temporal_features(features.cuda(), diagnostics=True)
            logits = model.auxiliary_head(temporal).flatten()
            gates = observed["gate"]
            explicit_stats = torch.stack(
                (
                    gates.mean(dim=-1),
                    gates.amax(dim=-1),
                    gates.std(dim=-1, unbiased=False),
                ),
                dim=-1,
            )
            reconstructed_temporal = model.read_gate_statistics(explicit_stats)
            gate_stats_max_abs_difference = max(
                gate_stats_max_abs_difference,
                float((reconstructed_temporal - temporal).abs().max().cpu()),
            )
            require(gates.shape == (len(batch_indices), 8, 196)
                    and gates.dtype == torch.float32
                    and torch.isfinite(gates).all()
                    and gates.min() >= 0 and gates.max() <= 1,
                    f"Invalid gate-map shape/values: {model_name}")
            logits_parts.append(logits.cpu().numpy())
            gate_parts.append(gates.cpu().numpy())
    logits = np.concatenate(logits_parts).astype(np.float32, copy=False)
    gates = np.concatenate(gate_parts).astype(np.float32, copy=False)
    require(logits.shape == (len(cell_indices),) and gates.shape == (len(cell_indices), 8, 196),
            f"Extraction output shapes: {model_name}")
    require(all(not buffer.requires_grad for buffer in model.buffers()),
            f"Buffer unexpectedly requires gradients: {model_name}")
    buffers_after = {name: stream_sha(value) for name, value in model.named_buffers()}
    require(buffers_after == buffers_before, f"BatchNorm/model buffers changed: {model_name}")

    n_train, n_cal = len(train_indices), len(cal_indices)
    train_slice = slice(0, n_train)
    cal_slice = slice(n_train, n_train + n_cal)
    dev_slice = slice(n_train + n_cal, len(cell_indices))
    train_pixel_motion = (
        data_cpu[torch.as_tensor(train_indices)][:, 1:, :5].abs().mean(dim=(1, 2, 3, 4)).numpy()
    )
    dev_pixel_motion = (
        data_cpu[torch.as_tensor(panel_dev)][:, 1:, :5].abs().mean(dim=(1, 2, 3, 4)).numpy()
    )
    require(np.array_equal(logits[cal_slice], calibration_reference),
            f"Calibration O logits differ in row order: {model_name}")
    max_abs_logit_difference = float(
        np.max(np.abs(logits[dev_slice].astype(np.float64) - dev_reference.astype(np.float64)))
    )
    require(max_abs_logit_difference <= 1e-5,
            f"Original O max absolute difference {max_abs_logit_difference}")
    calibration_flips = {}
    dev_flips = {}
    for name, rank in (("5_percent", 21), ("1_percent", 5)):
        threshold = np.sort(calibration_reference)[-rank]
        calibration_flips[name] = int(np.count_nonzero(
            (logits[cal_slice] > threshold) != (calibration_reference > threshold)
        ))
        dev_flips[name] = int(np.count_nonzero(
            (logits[dev_slice] > threshold) != (dev_reference > threshold)
        ))
    require(all(v == 0 for v in calibration_flips.values())
            and all(v == 0 for v in dev_flips.values()),
            f"Original O threshold mismatch: {model_name}")

    raw_scores = logits[dev_slice]
    labels_dev = labels_all[panel_dev]
    train_labels = labels_all[train_indices]
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_name(f"{output.name}.{uuid.uuid4().hex}.partial")
    with temp_output.open("xb") as stream:
        np.savez_compressed(
            stream,
            train_indices=train_indices,
            train_labels=train_labels,
            train_o=logits[train_slice],
            train_gates=gates[train_slice],
            train_pixel_motion=train_pixel_motion,
            calibration_indices=cal_indices,
            calibration_o=logits[cal_slice],
            calibration_gates=gates[cal_slice],
            dev_indices=panel_dev,
            dev_labels=labels_dev,
            dev_o=raw_scores,
            dev_gates=gates[dev_slice],
            dev_pixel_motion=dev_pixel_motion,
        )
    artifact_digest = sha(temp_output)
    item = {
        "b4_model": model_name,
        "seed": args.seed,
        "source": args.source,
        "arm": args.arm,
        "regime": "D",
        "checkpoint_sha256": sha(checkpoint_path),
        "scores_sha256": sha(score_path),
        "complete_sha256": sha(complete_path),
        "schedule_sha256": sha(schedule_path),
        "train_indices_sha256": hashlib.sha256(train_indices.astype("<i8").tobytes()).hexdigest(),
        "cal_indices_sha256": hashlib.sha256(cal_indices.astype("<i8").tobytes()).hexdigest(),
        "dev_indices_sha256": hashlib.sha256(panel_dev.astype("<i8").tobytes()).hexdigest(),
        "train_rows": int(n_train),
        "calibration_rows": int(n_cal),
        "development_rows": int(len(panel_dev)),
        "train_visits": int(sum(map(int, cell["visits_by_row"].values()))),
        "logit_replay_max_abs_difference": max_abs_logit_difference,
        "calibration_rank_flips": calibration_flips,
        "development_rank_flips": dev_flips,
        "gate_shape": list(gates.shape),
        "gate_spatial_flatten_order": "row-major 14x14, unchanged from model.gate output",
        "gate_statistic_reconstruction_max_abs_difference": gate_stats_max_abs_difference,
        "model_eval": True,
        "inference_mode": True,
        "buffers_unchanged": True,
        "semantic_head_loaded": False,
        "wall_seconds": perf_counter() - started,
        "cuda_peak_bytes": int(torch.cuda.max_memory_allocated()),
        "free_bytes_after": int(shutil.disk_usage(project).free),
        "artifact_sha256": artifact_digest,
    }
    temp_output.replace(output)
    write_receipt(receipt_path, item)
    print(json.dumps(item, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
