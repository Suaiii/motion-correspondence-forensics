"""Read-only A-R4 replay diagnostic for the first strict-logit mismatch."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


PROJECT = Path("/root/autodl-tmp/cvpr27")
RUN_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
B4_REL = Path("runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1")
EXPECTED = (103, "H", "i1d1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(value):
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    project = args.project.resolve()
    root = project / RUN_REL
    b4 = project / B4_REL
    manifest = json.loads((root / "snapshot" / "debug-replay-code.json").read_text())
    require(
        manifest["code_commit"] == args.code_sha
        and manifest["script_sha256"] == sha(__file__),
        "Debug script does not match its execution manifest",
    )
    output = root / "debug-replay-103-H-i1d1.json"
    require(not output.exists(), "Read-only replay debug output already exists")
    sys.path.insert(0, str((root / "snapshot" / "b4-code").resolve()))
    sys.path.insert(1, str((root / "snapshot" / "frozen-trainer").resolve()))

    import numpy as np
    import torch
    from b3_train import new_model, old_config
    from b4_protocol import context, inputs

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cfg, run_key = context(b4, reserve=0)
    admission = json.loads((root / "input-admission.json").read_text())
    seed, source, arm = EXPECTED
    identity = f"{seed}-{source}-{arm}-D"
    model_record = admission["models"][str(seed)][f"{source}/{arm}"]
    model_dir = b4 / "models" / model_record["name"]
    checkpoint = model_dir / "latest.pt"
    score_path = model_dir / "scores.npz"
    require(
        args.code_sha == json.loads((root / "run-code.json").read_text())["execution_code_sha"],
        "Debug code SHA differs from deployed run",
    )
    require(
        cfg["steps"] == 612
        and cfg["visits"] == 38560
        and model_record["name"] == identity
        and sha(checkpoint) == model_record["checkpoint_sha256"]
        and sha(score_path) == model_record["scores_sha256"],
        "Debug endpoint identity",
    )

    frozen, indices, layouts, _ = inputs(b4, cfg)
    calibration_indices = np.asarray(indices["calibration"], dtype=np.int64)
    development_indices = np.sort(np.asarray(layouts["993"], dtype=np.int64).ravel())
    scores = np.load(score_path, allow_pickle=False)
    require(
        np.array_equal(scores["cal_indices"], calibration_indices)
        and np.array_equal(scores["dev_indices"], development_indices),
        "Archived score row order",
    )
    calibration_reference = scores["calibration"].astype(np.float64)
    development_reference = scores["original"].astype(np.float64)

    recipe = old_config(b4, cfg)
    model = new_model(cfg, recipe, frozen, seed, arm)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(
        checkpoint_state["step"] == 612
        and checkpoint_state["visits"] == 38560
        and checkpoint_state["identity"]["seed"] == seed
        and checkpoint_state["identity"]["direction"] == source
        and checkpoint_state["identity"]["arm"] == arm
        and checkpoint_state["identity"]["regime"] == "D",
        "Checkpoint endpoint identity",
    )
    model.load_state_dict(checkpoint_state["model"], strict=True)
    del checkpoint_state
    model.eval()
    buffers_before = {name: tensor_sha(value) for name, value in model.named_buffers()}

    indices_all = np.concatenate((calibration_indices, development_indices))
    plain_parts, diagnostic_parts = [], []
    gate_shape = None
    with torch.inference_mode():
        for batch in torch.as_tensor(indices_all, dtype=torch.long).split(8):
            features = frozen["residual"][batch].cuda()
            diagnostic_temporal, observed = model.temporal_features(
                features, diagnostics=True
            )
            diagnostic_logits = model.auxiliary_head(diagnostic_temporal).flatten()
            plain_temporal, _ = model.temporal_features(features, diagnostics=False)
            plain_logits = model.auxiliary_head(plain_temporal).flatten()
            gates = observed["gate"]
            require(
                gates.shape == (len(batch), 8, 196)
                and torch.isfinite(gates).all(),
                "Diagnostic gate-map shape or values",
            )
            gate_shape = list(gates.shape)
            diagnostic_parts.append(diagnostic_logits.cpu().numpy())
            plain_parts.append(plain_logits.cpu().numpy())

    diagnostic_logits = np.concatenate(diagnostic_parts).astype(np.float64)
    plain_logits = np.concatenate(plain_parts).astype(np.float64)
    calibration_end = len(calibration_indices)
    differences = {
        "diagnostics_true_vs_reference": {
            "calibration_max_abs": float(np.max(np.abs(
                diagnostic_logits[:calibration_end] - calibration_reference
            ))),
            "development_max_abs": float(np.max(np.abs(
                diagnostic_logits[calibration_end:] - development_reference
            ))),
        },
        "diagnostics_false_vs_reference": {
            "calibration_max_abs": float(np.max(np.abs(
                plain_logits[:calibration_end] - calibration_reference
            ))),
            "development_max_abs": float(np.max(np.abs(
                plain_logits[calibration_end:] - development_reference
            ))),
        },
        "diagnostics_true_vs_false_max_abs": float(np.max(
            np.abs(diagnostic_logits - plain_logits)
        )),
    }

    flips = {}
    for route_name, values in (
        ("diagnostics_true", diagnostic_logits),
        ("diagnostics_false", plain_logits),
    ):
        cal_values = values[:calibration_end]
        dev_values = values[calibration_end:]
        route_flips = {}
        for rank_name, rank in (("5_percent", 21), ("1_percent", 5)):
            threshold = np.sort(calibration_reference)[-rank]
            route_flips[rank_name] = {
                "calibration": int(np.count_nonzero(
                    (cal_values > threshold) != (calibration_reference > threshold)
                )),
                "development": int(np.count_nonzero(
                    (dev_values > threshold) != (development_reference > threshold)
                )),
            }
        flips[route_name] = route_flips

    buffers_after = {name: tensor_sha(value) for name, value in model.named_buffers()}
    require(buffers_before == buffers_after, "BN/model buffers changed during debug replay")
    result = {
        "status": "read_only_replay_debug_complete",
        "code_sha": args.code_sha,
        "b4_model": identity,
        "checkpoint_sha256": sha(checkpoint),
        "scores_sha256": sha(score_path),
        "rows": {
            "calibration": int(len(calibration_indices)),
            "development": int(len(development_indices)),
        },
        "gate_batch_shape": gate_shape,
        "max_abs_differences": differences,
        "threshold_flips": flips,
        "buffers_unchanged": True,
        "model_eval": not model.training,
        "inference_mode": True,
        "raw_logits_saved": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    temp = output.with_name(output.name + ".partial")
    temp.write_text(payload)
    temp.replace(output)
    print(payload.rstrip())


if __name__ == "__main__":
    main()
