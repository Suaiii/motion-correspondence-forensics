"""Fixed-sample input and N3 initialization replay; never scores a detector."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import subprocess

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
RUN = ROOT / "runs/snn_ab_20261213_v1/opt_b/b7_n3_init_audit_v1"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))
N3 = ROOT / "runs/r016_training_20261201/n3"
OLD = ROOT / "runs/r016_temporal_20261210/independent_long_seed17_v1"
CURRENT = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt"
QUALIFICATION = ROOT / "runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl"
B4 = ROOT / "runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1"
TRAINER = B4 / "frozen-trainer"
SCALE_WEIGHT = OLD / "scaled/scaled.pt"
SEEDS = (101, 103, 107)
ARMS = ("i1d1", "i1d0")
RANDOM_INITIAL_SHA = {
    101: "e3c6ca338ac274947a05e9e8be27e13a8b3bd8e3601537b558104f643f03d20f",
    103: "b3dc4d0ae1018af89c78fa34735996b217ed4c91d41a05def578a8a2e2d9a3ef",
    107: "ba8f93bf907daa79a68804e404c1debdfc80b77275b75b7abd76e7108dadfc00",
}


def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def digest_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def digest_state(state):
    values = {name: digest_tensor(value) for name, value in state.items()}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def report(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def deterministic_rows():
    n3_manifest = [json.loads(line) for line in (N3 / "manifest.jsonl").open()]
    n3_cache = torch.load(N3 / "features.pt", map_location="cpu", mmap=True, weights_only=True)
    n3_cache_rows = {(row["sample_id"], row.get("condition", "original")): index
                     for index, row in enumerate(n3_cache["rows"])}
    n3_selected = []
    for role in ("kinetics400", "pika"):
        rows = [row for row in n3_manifest if row["split"] == "train" and
                (row["real_source"] or row["generator"]) == role]
        rows.sort(key=lambda row: hashlib.sha256(
            f"B7-input-v1|{row['sample_id']}".encode()).hexdigest())
        for row in rows[:3]:
            row = dict(row)
            row["cache_index"] = n3_cache_rows[(row["sample_id"], "original")]
            n3_selected.append(row)

    current = torch.load(CURRENT, map_location="cpu", mmap=True, weights_only=True)
    current_rows = current["rows"]
    current_selected = []
    for role in ("real", "HunyuanVideo", "Wan2.1"):
        rows = [(index, row) for index, row in enumerate(current_rows)
                if row["split"] == "train" and
                (row.get("archive_role") or row.get("generator") or "real") == role]
        rows.sort(key=lambda item: hashlib.sha256(
            f"B7-input-v1|{item[1]['sample_id']}".encode()).hexdigest())
        for index, row in rows[:3]:
            current_selected.append(dict(row, cache_index=index))
    return n3_selected, n3_cache, current_selected, current


def feature_diff(reference, replay):
    ref = reference.detach().cpu().double().numpy()
    got = replay.detach().cpu().double().numpy()
    max_abs = float(np.max(np.abs(ref - got)))
    denominator = np.linalg.norm(ref.reshape(len(ref), -1), axis=1) * \
        np.linalg.norm(got.reshape(len(got), -1), axis=1)
    numerator = np.sum(ref.reshape(len(ref), -1) * got.reshape(len(got), -1), axis=1)
    cosine = np.divide(numerator, denominator, out=np.ones_like(numerator),
                       where=denominator > 1e-30)
    return max_abs, float(np.min(cosine))


def input_replay():
    import av
    from audit_native_windows import audit
    from cache_native_pairs import normalize
    from features import decode, encode, load_backbone, pixel_residual

    torch.set_num_threads(2)
    n3_rows, n3_cache, current_rows, current = deterministic_rows()
    selected = []
    n3_pixels = []
    for row in n3_rows:
        if sha(row["path"]) != row["expected_sha256"]:
            raise ValueError(f"N3 selected media SHA changed: {row['sample_id']}")
        pixels, pts = decode(row["path"], match_three_fps=True)
        cached_pts = n3_cache["rows"][row["cache_index"]]["pts_seconds"]
        if list(pts) != cached_pts:
            raise ValueError(f"N3 selected PTS changed: {row['sample_id']}")
        n3_pixels.append(pixels)
        selected.append({"pool": "N3", "sample_id": row["sample_id"], "role":
                         row["real_source"] or row["generator"], "cache_index": row["cache_index"],
                         "media_sha256": row["expected_sha256"], "pts": pts,
                         "distinct_pts": len(set(pts))})

    qualification = {row["sample_id"]: row for row in
                     (json.loads(line) for line in QUALIFICATION.open()) if row.get("eligible")}
    current_pixels = []
    for row in current_rows:
        source = qualification.get(row["sample_id"])
        if source is None:
            raise ValueError(f"Missing qualified B4 source row: {row['sample_id']}")
        live = audit(source)
        if not live["eligible"]:
            raise ValueError(f"B4 native input audit failed: {row['sample_id']}: {live.get('reason')}")
        if live["dense_pts"] != row["dense_pts"]:
            raise ValueError(f"B4 native PTS differ from frozen cache metadata: {row['sample_id']}")
        pixels = normalize(live, exact_grid=True)
        if tuple(pixels.shape) != (8, 3, 224, 224) or pixels.dtype != torch.float32:
            raise ValueError(f"B4 normalized RGB shape/dtype mismatch: {row['sample_id']}")
        current_pixels.append(pixels)
        selected.append({"pool": "B4", "sample_id": row["sample_id"],
                         "role": row.get("archive_role") or row.get("generator") or "real",
                         "cache_index": row["cache_index"], "media_sha256": row["expected_sha256"],
                         "pts": [str(value) for value in live["dense_pts"]], "distinct_pts": 8})

    backbone = load_backbone(ROOT / "cache/xclip-base-patch16-d6184e3", "cuda")
    torch.cuda.reset_peak_memory_stats()
    n3_encoded = encode(backbone, torch.stack(n3_pixels).cuda())
    current_encoded = encode(backbone, torch.stack(current_pixels).cuda())
    n3_results, current_results = {}, {}
    n3_indices = [row["cache_index"] for row in n3_rows]
    current_indices = [row["cache_index"] for row in current_rows]
    n3_cpu_residual = pixel_residual(torch.stack(n3_pixels))
    current_cpu_residual = pixel_residual(torch.stack(current_pixels))
    n3_cpu_diff = feature_diff(n3_cache["residual"][n3_indices, :, :5], n3_cpu_residual)
    current_cpu_diff = feature_diff(current["residual"][current_indices, :, :5], current_cpu_residual)
    if n3_cpu_diff[0] > 1e-6 or current_cpu_diff[0] > 1e-6:
        raise ValueError("Deterministic CPU pixel residual replay exceeded tolerance")
    for name in ("residual", "video", "trajectory"):
        n3_ref = n3_cache[name][n3_indices]
        n3_got = n3_encoded[name].cpu()
        current_ref = current[name][current_indices]
        current_got = current_encoded[name].cpu()
        n3_results[name] = {"max_abs": feature_diff(n3_ref, n3_got)[0],
                            "min_cosine": feature_diff(n3_ref, n3_got)[1],
                            "reference_sha256": digest_tensor(n3_ref),
                            "replay_sha256": digest_tensor(n3_got)}
        current_results[name] = {"max_abs": feature_diff(current_ref, current_got)[0],
                                 "min_cosine": feature_diff(current_ref, current_got)[1],
                                 "reference_sha256": digest_tensor(current_ref),
                                 "replay_sha256": digest_tensor(current_got)}
        if n3_results[name]["max_abs"] > 1e-4 or n3_results[name]["min_cosine"] < .99999:
            raise ValueError(f"N3 cached {name} differs from its sampled replay")
        if current_results[name]["max_abs"] > 1e-4 or current_results[name]["min_cosine"] < .99999:
            raise ValueError(f"B4 cached {name} differs from its sampled replay")

    # Deliberate row and channel mutations must be detectable by the same comparator.
    row_shift = float(torch.max(torch.abs(n3_encoded["residual"][:-1] -
                                           n3_encoded["residual"][1:])))
    swapped = n3_encoded["residual"][:, :, [1, 0, 2, 3, 4, 5, 6]]
    channel_swap = float(torch.max(torch.abs(n3_encoded["residual"] - swapped)))
    if row_shift <= 1e-6 or channel_swap <= 1e-6:
        raise ValueError("Input replay negative controls failed to perturb tensors")
    receipt = {
        "status": "replayed",
        "samples": selected,
        "n3": n3_results,
        "b4": current_results,
        "cpu_pixel_residual": {
            "n3_max_abs": n3_cpu_diff[0], "n3_min_cosine": n3_cpu_diff[1],
            "b4_max_abs": current_cpu_diff[0], "b4_min_cosine": current_cpu_diff[1],
        },
        "channel_order": ["laplace_diff", "edge_diff", "chroma_absdiff",
                          "rgb_absdiff", "rgb_second_diff", "patch_displacement",
                          "patch_curvature"],
        "negative_controls": {"one_row_shift_max_abs": row_shift,
                              "swap_pixel_channels_max_abs": channel_swap},
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "xclip_sha256": sha(ROOT / "cache/xclip-base-patch16-d6184e3/model.safetensors"),
        "input_detector_scores_computed": False,
    }
    report(RUN / "input-replay.json", receipt)
    return receipt


def load_backbone_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    return checkpoint


def initialization_replay():
    sys.path.insert(0, str(TRAINER))
    from train_temporal import make_scoring_model

    torch.set_num_threads(2)
    n3_rows, n3_cache, _, current = deterministic_rows()
    selected_train = []
    for row in current["rows"]:
        if row["split"] == "train":
            selected_train.append(row)
    selected_train.sort(key=lambda row: hashlib.sha256(
        f"B7-init-batch-v1|{row['sample_id']}".encode()).hexdigest())
    # Fixed training-only material, six clips spanning the registered roles.
    train_indices = [index for index, row in enumerate(current["rows"])
                     if row["split"] == "train"]
    by_role = defaultdict(list)
    for index in train_indices:
        row = current["rows"][index]
        by_role[row.get("archive_role") or row.get("generator") or "real"].append(index)
    batch_indices = []
    for role in ("real", "HunyuanVideo", "Wan2.1"):
        group = sorted(by_role[role], key=lambda index: hashlib.sha256(
            f"B7-init-batch-v1|{current['rows'][index]['sample_id']}".encode()).hexdigest())
        batch_indices.extend(group[:2])
    batch = current["residual"][batch_indices].cuda()
    source_state = load_backbone_state(SCALE_WEIGHT)
    excluded_prefixes = ("auxiliary_head.", "classifier.")
    source_temporal = {key: value for key, value in source_state.items()
                       if not key.startswith(excluded_prefixes)}
    summaries = []
    heads_by_seed = {}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            random_model = make_scoring_model(arm, current, 2.0,
                                              atan_backward="triton" if arm == "i1d1" else "torch").cuda()
            random_model.eval()
            initial_state = random_model.state_dict()
            initial_sha = digest_state(initial_state)
            if initial_sha != RANDOM_INITIAL_SHA[seed]:
                raise ValueError(f"Random reference initialization mismatch for {seed}/{arm}")
            target_temporal = {key: value for key, value in initial_state.items()
                               if not key.startswith(excluded_prefixes)}
            if set(source_temporal) != set(target_temporal):
                raise ValueError(f"Temporal key set mismatch for {seed}/{arm}")
            if len(source_temporal) != 117:
                raise ValueError(f"Unexpected temporal tensor count for {seed}/{arm}")
            key_checks = []
            for key in sorted(target_temporal):
                source = source_temporal[key]
                target = target_temporal[key]
                if source.shape != target.shape or source.dtype != target.dtype:
                    raise ValueError(f"Tensor schema mismatch {seed}/{arm}/{key}")
                if not torch.isfinite(source).all():
                    raise ValueError(f"Nonfinite checkpoint tensor {key}")
                key_checks.append({"key": key, "shape": list(source.shape), "dtype": str(source.dtype),
                                   "bn_buffer": any(token in key for token in
                                                    ("running_mean", "running_var", "num_batches_tracked")),
                                   "sha256": digest_tensor(source)})
            head_before = {key: digest_tensor(value) for key, value in initial_state.items()
                           if key.startswith(excluded_prefixes)}
            if seed in heads_by_seed and heads_by_seed[seed] != head_before:
                raise ValueError(f"Random head initialization differs across arms for seed {seed}")
            heads_by_seed[seed] = head_before
            transferred_state = dict(initial_state)
            transferred_state.update(source_temporal)
            random_model.load_state_dict(transferred_state, strict=True)
            loaded_state = random_model.state_dict()
            for key, value in source_temporal.items():
                if not torch.equal(loaded_state[key].detach().cpu(), value.detach().cpu()):
                    raise ValueError(f"Loaded tensor differs from source: {seed}/{arm}/{key}")
            if any(digest_tensor(random_model.state_dict()[key]) != value
                   for key, value in head_before.items()):
                raise ValueError(f"Fresh head changed during transfer {seed}/{arm}")
            random_model.eval()
            preexisting_buffers = {key: value.detach().clone() for key, value in random_model.named_buffers()}
            activations = []
            hooks = [block.register_forward_hook(
                lambda module, inputs, output, sink=activations: sink.append(output[0].detach()))
                for block in random_model.blocks]
            with torch.inference_mode():
                temporal, _ = random_model.temporal_features(batch)
            for hook in hooks:
                hook.remove()
            for key, value in random_model.named_buffers():
                if not torch.equal(value, preexisting_buffers[key]):
                    raise ValueError(f"Eval forward updated buffer {key}")
            layers = []
            for index, value in enumerate(activations):
                if not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite activation at block {index}")
                std = float(value.float().std(unbiased=False))
                nonzero = float((value != 0).float().mean())
                if std <= 1e-8 or nonzero <= 0:
                    raise ValueError(f"Collapsed activation at block {index}")
                layers.append({"block": index, "shape": list(value.shape), "std": std,
                               "nonzero_fraction": nonzero})
            summaries.append({
                "seed": seed, "arm": arm, "scale": 2.0, "temporal_tensor_count": len(key_checks),
                "random_initial_state_sha256": initial_sha,
                "key_checks": key_checks, "head_initial_sha256": head_before,
                "classifier_loaded": False, "auxiliary_head_loaded": False,
                "optimizer_loaded": False, "bn_buffers_loaded_with_backbone": True,
                "eval_bn_update": False, "layers": layers,
                "temporal_output_shape": list(temporal.shape),
                "temporal_output_finite": bool(torch.isfinite(temporal).all()),
                "temporal_output_std": float(temporal.float().std(unbiased=False)),
            })
    receipt = {
        "status": "replayed", "source_weight_sha256": sha(SCALE_WEIGHT),
        "batch_indices": batch_indices,
        "batch_samples": [current["rows"][index]["sample_id"] for index in batch_indices],
        "batch_roles": [current["rows"][index].get("archive_role") or
                        current["rows"][index].get("generator") or "real" for index in batch_indices],
        "results": summaries, "detector_scores_computed": False, "weights_updated": False,
    }
    report(RUN / "initialization-replay.json", receipt)
    return receipt


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("input-replay", "initialization-replay"))
    parser.add_argument("--locked", action="store_true")
    args = parser.parse_args()
    if not args.locked:
        if sha(PUBLIC) != PUBLIC_SHA:
            raise ValueError("Public GPU helper SHA changed")
        subprocess.run([sys.executable, str(PUBLIC), "gpu-exec", "--",
                        sys.executable, __file__, args.phase, "--locked"], check=True)
        return
    RUN.mkdir(parents=True, exist_ok=True)
    result = input_replay() if args.phase == "input-replay" else initialization_replay()
    print(json.dumps({"status": "ok", "phase": args.phase,
                      "rows": len(result.get("samples", result.get("results", [])))}, sort_keys=True))


if __name__ == "__main__":
    main()
