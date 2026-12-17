"""Run the preregistered B4-D gate extraction queue, one locked model at a time."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


PROJECT = Path("/root/autodl-tmp/cvpr27")
RUN_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
HELPER_REL = Path("runs/snn_ab_20261213_v1/tools/snn_ab_shared.py")
SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def validate_cell(root, seed, source, arm):
    name = f"{seed}-{source}-{arm}-D"
    artifact = root / "cells" / f"{name}.npz"
    receipt_path = artifact.with_suffix(".json")
    if not artifact.is_file() or not receipt_path.is_file():
        raise ValueError(f"Cannot resume incomplete cell: {name}")
    receipt = json.loads(receipt_path.read_text())
    if sha(artifact) != receipt["artifact_sha256"]:
        raise ValueError(f"Cell artifact SHA mismatch: {name}")
    if (
        receipt["seed"] != seed
        or receipt["source"] != source
        or receipt["arm"] != arm
        or receipt["regime"] != "D"
        or receipt["train_rows"] != 798
        or receipt["calibration_rows"] != 400
        or receipt["development_rows"] != 2979
        or receipt["gate_shape"] != [3777, 8, 196]
        or receipt["semantic_head_loaded"] is not False
        or receipt["model_eval"] is not True
        or receipt["inference_mode"] is not True
        or receipt["buffers_unchanged"] is not True
        or receipt["train_visits"] != 38560
        or receipt["logit_replay_max_abs_difference"] > 1e-5
        or receipt["gate_statistic_reconstruction_max_abs_difference"] > 1e-6
        or receipt["calibration_rank_flips"] != {"5_percent": 0, "1_percent": 0}
        or receipt["development_rank_flips"] != {"5_percent": 0, "1_percent": 0}
    ):
        raise ValueError(f"Cell engineering receipt mismatch: {name}")
    return receipt


def run_cell(root, helper, script, seed, source, arm, log_dir):
    name = f"{seed}-{source}-{arm}-D"
    artifact = root / "cells" / f"{name}.npz"
    receipt_path = artifact.with_suffix(".json")
    if artifact.exists() or receipt_path.exists():
        return validate_cell(root, seed, source, arm), {
            "status": "reused",
            "wall_seconds": 0.0,
            "gpu_wait_seconds": 0.0,
            "gpu_uuid": None,
            "log_sha256": None,
        }

    command = [
        sys.executable, str(helper), "gpu-exec", "--",
        sys.executable, "-u", str(script), str(seed), source, arm,
    ]
    env = {
        **os.environ,
        "PYTHONPATH": str((root / "snapshot" / "frozen-trainer").resolve()),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    log_path = log_dir / f"{name}.log"
    attempt = 1
    while log_path.exists():
        attempt += 1
        log_path = log_dir / f"{name}.attempt-{attempt:02d}.log"
    started = time.perf_counter()
    with log_path.open("xb") as log:
        proc = subprocess.run(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    text = log_path.read_text(errors="replace")
    match = re.search(r"GPU acquired (\S+) wait_s ([\d.]+)", text)
    code = {
        "status": "passed" if proc.returncode == 0 and match else "failed",
        "exit_code": int(proc.returncode),
        "wall_seconds": elapsed,
        "gpu_wait_seconds": float(match.group(2)) if match else None,
        "gpu_uuid": match.group(1) if match else None,
        "log": str(log_path.relative_to(PROJECT)),
        "log_sha256": sha(log_path),
    }
    if proc.returncode != 0 or not match:
        raise RuntimeError(f"GPU-locked cell failed or did not acquire lock: {name}, see {log_path}")
    return validate_cell(root, seed, source, arm), code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    root = project / RUN_REL
    helper = project / HELPER_REL
    script = root / "snapshot" / "mechanism_a" / "ar4_extract.py"
    config_path = root / "config.json"
    admission_path = root / "input-admission.json"
    if not root.is_dir() or not helper.is_file() or not script.is_file() or not admission_path.is_file():
        raise FileNotFoundError("A-R4 snapshot or input admission missing")
    if sha(helper) != json.loads(config_path.read_text())["shared_helper_sha256"]:
        raise ValueError("Shared locked GPU helper changed")
    if (root / "queue-exit.json").exists():
        raise FileExistsError("A-R4 queue exit already exists")
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)

    state_path = root / "queue-state.json"
    results = {}
    pilot_cells = [(101, source, arm) for source in SOURCES for arm in ARMS]
    remaining = [
        (seed, source, arm)
        for seed in SEEDS[1:]
        for source in SOURCES
        for arm in ARMS
    ]
    try:
        for seed, source, arm in pilot_cells:
            receipt, execution = run_cell(root, helper, script, seed, source, arm, log_dir)
            results[f"{seed}-{source}-{arm}-D"] = {
                "receipt_sha256": sha(root / "cells" / f"{seed}-{source}-{arm}-D.json"),
                "execution": execution,
                "gate_statistic_reconstruction_max_abs_difference":
                    receipt["gate_statistic_reconstruction_max_abs_difference"],
                "logit_replay_max_abs_difference": receipt["logit_replay_max_abs_difference"],
                "calibration_rank_flips": receipt["calibration_rank_flips"],
                "development_rank_flips": receipt["development_rank_flips"],
            }
            atomic_json(state_path, {
                "status": "running_seed101_admission",
                "code_sha": args.code_sha,
                "completed_cells": len(results),
                "cells": results,
            })
        for name in results:
            row = results[name]
            if row["gate_statistic_reconstruction_max_abs_difference"] > 1e-6:
                raise ValueError(f"Seed-101 pilot admission gate failed: {name}")
        atomic_json(root / "pilot-admission.json", {
            "status": "passed",
            "code_sha": args.code_sha,
            "cells": {key: results[key] for key in sorted(results)},
            "model_count": len(results),
        })

        for seed, source, arm in remaining:
            receipt, execution = run_cell(root, helper, script, seed, source, arm, log_dir)
            name = f"{seed}-{source}-{arm}-D"
            results[name] = {
                "receipt_sha256": sha(root / "cells" / f"{name}.json"),
                "execution": execution,
                "gate_statistic_reconstruction_max_abs_difference":
                    receipt["gate_statistic_reconstruction_max_abs_difference"],
            }
            atomic_json(state_path, {
                "status": "running_full_queue",
                "code_sha": args.code_sha,
                "completed_cells": len(results),
                "cells": results,
            })
        if len(results) != 56:
            raise ValueError(f"Expected 56 model cells, got {len(results)}")
        status = {
            "exit_code": 0,
            "status": "passed",
            "code_sha": args.code_sha,
            "models": 56,
            "cells": results,
            "free_bytes": shutil.disk_usage(project).free,
        }
        atomic_json(root / "queue-exit.json", status)
        atomic_json(state_path, {
            "status": "completed",
            "exit_code": 0,
            "code_sha": args.code_sha,
            "completed_cells": len(results),
            "queue_exit_sha256": sha(root / "queue-exit.json"),
        })
        print(json.dumps(status, sort_keys=True, separators=(",", ":")))
    except Exception as error:
        failure_path = root / f"queue-failure-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        atomic_json(failure_path, {
            "status": "failed_attempt",
            "code_sha": args.code_sha,
            "completed_cells": len(results),
            "error": repr(error),
            "cells": results,
            "free_bytes": shutil.disk_usage(project).free,
        })
        atomic_json(state_path, {
            "status": "failed_attempt_resumable_after_review",
            "code_sha": args.code_sha,
            "completed_cells": len(results),
            "failure_receipt": str(failure_path.relative_to(project)),
        })
        raise


if __name__ == "__main__":
    main()
