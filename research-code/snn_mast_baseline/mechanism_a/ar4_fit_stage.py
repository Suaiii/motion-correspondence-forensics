"""Fit and seal all 280 A-R4 scalar coefficients using training rows only."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ar4_fit import fit_beta
from ar4_gate import variants


SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")
VARIANTS = ("N", "S", "T", "U", "I")
RUN_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cell_name(seed, source, arm):
    return f"{seed}-{source}-{arm}-D"


def read_cell(root, seed, source, arm):
    name = cell_name(seed, source, arm)
    artifact = root / "cells" / f"{name}.npz"
    receipt_path = artifact.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text())
    if sha(artifact) != receipt["artifact_sha256"]:
        raise ValueError(f"Cell artifact digest differs: {name}")
    with np.load(artifact, allow_pickle=False) as data:
        train_gates = data["train_gates"]
        train_o = data["train_o"].astype(np.float64)
        train_y = data["train_labels"].astype(np.float64)
        train_indices = data["train_indices"]
    if train_gates.shape != (798, 8, 196):
        raise ValueError(f"Training gate map shape: {name}")
    if len(np.unique(train_indices)) != 798 or set(np.unique(train_y)) != {0.0, 1.0}:
        raise ValueError(f"Training row or label identity: {name}")
    return artifact, receipt, train_gates, train_o, train_y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("/root/autodl-tmp/cvpr27"))
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    root = args.project / RUN_REL
    if not (root / "queue-exit.json").is_file():
        raise ValueError("Extraction queue has not exited successfully")
    queue = json.loads((root / "queue-exit.json").read_text())
    if queue.get("exit_code") != 0:
        raise ValueError("Extraction queue failed")
    if (root / "fit-seal.json").exists():
        raise FileExistsError("Training fit seal already exists")

    cells, fits = {}, {}
    for seed in SEEDS:
        for source in SOURCES:
            for arm in ARMS:
                key = (seed, source, arm)
                artifact, receipt, gates, original, labels = read_cell(root, *key)
                raw = variants(gates)
                cells[key] = (artifact, receipt, gates, original, labels, raw)
                fits[cell_name(*key)] = {}
                for variant in VARIANTS:
                    fitted = fit_beta(original, raw[variant], labels)
                    fits[cell_name(*key)][variant] = {
                        "input_artifact_sha256": sha(artifact),
                        "train_indices_sha256": receipt["train_indices_sha256"],
                        "variant": variant,
                        **fitted,
                    }
    if len(fits) != 56 or sum(map(len, fits.values())) != 280:
        raise ValueError("Expected 56 B4 models and 280 single-scalar fits")

    seal = {
        "status": "sealed_before_evaluation",
        "execution_code_sha": args.code_sha,
        "configuration_sha256": sha(root / "config.json"),
        "input_admission_sha256": sha(root / "input-admission.json"),
        "fit_count": 280,
        "model_count": 56,
        "training_rows_only": True,
        "training_fit": fits,
        "elapsed_cpu_seconds": time.perf_counter() - started,
    }
    payload = json.dumps(seal, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (root / "fit-seal.json").write_bytes(payload + b"\n")
    seal_path_sha = sha(root / "fit-seal.json")
    (root / "fit-seal.sha256").write_text(f"{seal_path_sha}  fit-seal.json\n")
    print(json.dumps({
        "status": "passed",
        "fit_count": 280,
        "models": 56,
        "fit_seal_sha256": seal_path_sha,
        "elapsed_cpu_seconds": seal["elapsed_cpu_seconds"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
