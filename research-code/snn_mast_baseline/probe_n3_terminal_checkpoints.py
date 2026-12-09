"""Trace matched N3 checkpoints on the original diagnostic training clips."""

import argparse
import json
from pathlib import Path

import torch

from diagnose_backbone import FEATURES, trace
from model import Detector
from run import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("initial_trace", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    initial = json.loads(args.initial_trace.read_text())
    cache_hash = digest(args.cache)
    if cache_hash != initial["input_cache_sha256"]:
        raise ValueError("cache differs from the original diagnostic")
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    indices = initial["diagnostic_rows"]
    if len(indices) != 8 or any(data["rows"][i]["split"] != "train"
                                 or data["rows"][i]["condition"] != "original" for i in indices):
        raise ValueError("expected eight original training clips")
    features = [data[field][indices] for field in FEATURES]
    labels = torch.tensor([data["rows"][i]["label"] for i in indices], dtype=torch.float32)
    video_dim = data["video"].shape[-1]
    del data

    variants = (
        ("atan", "independent_306_v1", "atan", 1.0, 1.0),
        ("scaled", "independent_306_v1", "scaled", 2.0, 1.0),
        ("terminal", "n3_output_scale_v1", "i1d1", 1.0, 2.0),
    )
    results = {}
    for name, folder, arm, scale, terminal_scale in variants:
        path = args.runs / folder / f"seed{args.seed}" / f"{arm}.pt"
        receipt = json.loads(path.with_suffix(".json").read_text())
        if (receipt["seed"], receipt["arm"], receipt["updates"], receipt["cache_sha256"]) != (
            args.seed, arm, 306, cache_hash
        ):
            raise ValueError(f"incompatible checkpoint receipt: {path}")
        if name == "terminal" and (
            receipt["scale"], receipt["block_output_scale"], receipt["readout"], receipt["bypass_transform"]
        ) != (1.0, 2.0, "ema", False):
            raise ValueError(f"incompatible terminal scale configuration: {path}")
        model = Detector(True, True, video_dim=video_dim, block_scale=scale,
                         block_output_scale=terminal_scale).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        values = trace(model, features, labels, independent=True)
        results[name] = dict(checkpoint_sha256=digest(path), trace=values)
    print(json.dumps(dict(seed=args.seed, training_clips=len(indices), device="cpu",
                          cache_sha256=cache_hash, by_arm=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
