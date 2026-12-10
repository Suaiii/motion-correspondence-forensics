"""Localize which block inputs account for the initial response to scale."""

import argparse
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch
from contextlib import ExitStack

import torch

from diagnose_backbone import FEATURES, trace
from model import Detector
from run import digest


def probe(cache, prior):
    prior = json.loads(prior.read_text())
    if digest(cache) != prior["input_cache_sha256"]:
        raise ValueError("expected the original diagnostic cache")
    data = torch.load(cache, map_location="cpu", weights_only=True)
    ids = prior["diagnostic_rows"]
    if len(ids) != 8 or any(data["rows"][i]["split"] != "train" for i in ids):
        raise ValueError("expected the original training microbatch")
    features = [data[name][ids] for name in FEATURES]
    labels = torch.tensor([data["rows"][i]["label"] for i in ids], dtype=torch.float32)
    del data

    variants = {
        "original": (),
        "qkv": (0, 1, 2),
        "mlp_hidden": (4,),
        "qkv_and_mlp_hidden": (0, 1, 2, 4),
        "whole_block": tuple(range(6)),
    }
    results = {}
    for name, scaled_sites in variants.items():
        torch.manual_seed(prior["seed"])
        model = Detector(True, True)

        def scale_at_sites(forward):
            def observe(tokens, activate, **kwargs):
                sites = iter(range(6))

                def apply_scale(value):
                    return activate(2 * value if next(sites) in scaled_sites else value)

                return forward(tokens, apply_scale, **kwargs)
            return observe

        with ExitStack() as stack:
            for block in model.blocks:
                stack.enter_context(patch.object(block, "forward", scale_at_sites(block.forward)))
            measured = trace(model, features, labels, independent=True)
        sites = {}
        for site in ("q", "k", "v", "attention", "mlp_hidden", "mlp_output"):
            rows = [v for k, v in measured["activations"].items() if k.endswith("." + site)]
            if len(rows) != 8:
                raise ValueError(f"missing layer trace for {site}")
            sites[site] = [
                dict(active=1 - v["post_zero"], saturated=v["post_one"], pre_max=v["pre_max"])
                for v in rows
            ]
        gradients = {
            parameter: median(v for k, v in measured["gradient_l2"].items() if k.endswith("." + parameter))
            for parameter in ("qkv.weight", "fc1.weight", "fc2.weight")
        }
        results[name] = dict(sites=sites, median_gradient_l2=gradients)
    return dict(seed=prior["seed"], train_clips=len(ids), cache_sha256=prior["input_cache_sha256"],
                device="cpu", variants=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prior_trace", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(probe(args.cache, args.prior_trace), indent=2, allow_nan=False))
