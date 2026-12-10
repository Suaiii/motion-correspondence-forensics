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
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--block-offset", action="store_true", help="trace the fixed block offset")
    variant.add_argument("--qkv-scale", action="store_true", help="trace Q/K/V-only scaling instead of terminal scaling")
    variant.add_argument("--long-run", type=Path,
                         help="compare the three base arms at 306 and 3060 updates")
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

    variants = {
        "atan": ("independent_306_v1", "atan", 1.0, {}),
        "scaled": ("independent_306_v1", "scaled", 2.0, {}),
    }
    if args.long_run is not None:
        variants["continuous"] = ("independent_306_v1", "continuous", 1.0, {})
        variants.update({
            f"{name}_3060": (args.long_run, arm, scale, {})
            for name, (_, arm, scale, _) in variants.items()
        })
    elif args.block_offset:
        variants["offset"] = ("n3_block_offset_v1", "i1d1", 1.0, {"block_offset": 0.25})
    elif args.qkv_scale:
        variants["qkv"] = ("n3_qkv_scale_v1", "i1d1", 1.0, {"block_qkv_scale": 2.0})
    else:
        variants["terminal"] = ("n3_output_scale_v1", "i1d1", 1.0, {"block_output_scale": 2.0})
    results = {}
    for name, (folder, arm, scale, activation_options) in variants.items():
        long_budget = name.endswith("_3060")
        if long_budget:
            path = args.runs / folder / arm / f"{arm}.pt"
        else:
            path = args.runs / folder / f"seed{args.seed}" / f"{arm}.pt"
        updates = 3060 if long_budget else 306
        receipt = json.loads(path.with_suffix(".json").read_text())
        if (receipt["seed"], receipt["arm"], receipt["updates"], receipt["cache_sha256"]) != (
            args.seed, arm, updates, cache_hash
        ):
            raise ValueError(f"incompatible checkpoint receipt: {path}")
        if activation_options:
            expected = dict(scale=1.0, block_output_scale=1.0, block_qkv_scale=1.0,
                            block_offset=0.0, readout="ema", bypass_transform=False)
            expected.update(activation_options)
            recorded = {"block_offset": 0.0, **receipt} if name != "offset" else receipt
            if name == "terminal":
                recorded.setdefault("block_qkv_scale", 1.0)
            if any(recorded.get(key) != value for key, value in expected.items()):
                raise ValueError(f"incompatible scaling configuration: {path}")
        if long_budget:
            expected = dict(scale=2.0, readout="ema", bypass_transform=False,
                            block_output_scale=1.0, block_qkv_scale=1.0, block_offset=0.0)
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise ValueError(f"incompatible long-training configuration: {path}")
        model = Detector(True, arm != "continuous", video_dim=video_dim, block_scale=scale,
                         **activation_options).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        values = trace(model, features, labels, independent=True)
        results[name] = dict(checkpoint_sha256=digest(path), trace=values)
    print(json.dumps(dict(seed=args.seed, training_clips=len(indices), device="cpu",
                          cache_sha256=cache_hash, by_arm=results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
