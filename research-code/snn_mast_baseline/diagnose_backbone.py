"""Measure the actual N3 forward and backward paths without changing their math."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch

from model import Detector, objective
from run import FEATURES, audit_rows, digest


def rms(value):
    return value.detach().square().mean().sqrt().item()


@torch.no_grad()
def activation_stats(before, after):
    return {
        "pre_min": before.min().item(),
        "pre_max": before.max().item(),
        "pre_rms": rms(before),
        "pre_negative_or_zero": (before <= 0).float().mean().item(),
        "pre_below_first_spike": (before < 0.5).float().mean().item(),
        "pre_at_or_above_last_spike": (before >= 3.5).float().mean().item(),
        "pre_outside_atan_support": ((before <= 0) | (before >= 4)).float().mean().item(),
        "post_zero": (after == 0).float().mean().item(),
        "post_one": (after == 1).float().mean().item(),
        "post_rms": rms(after),
    }


def trace(model, features, labels):
    original_activate = model.activate
    modules = {}
    activations = {}
    batch_norm = model.fusion[1]
    normalization = {
        "train": batch_norm.training,
        "batches_before": batch_norm.num_batches_tracked.item(),
    }

    def traced_activate(activate, names):
        names = iter(names)

        def observe(before):
            after = activate(before)
            name = next(names)
            activations[name] = activation_stats(before, after)
            before.register_hook(lambda gradient: activations[name].update(pre_grad_rms=rms(gradient)))
            after.register_hook(lambda gradient: activations[name].update(post_grad_rms=rms(gradient)))
            return after

        return observe

    def measure_block(block, prefix):
        forward = block.forward
        names = ("q", "k", "v", "attention", "mlp_hidden", "mlp_output")

        def observe(tokens, _activate):
            modules[prefix]["stream_before_attention_rms"] = rms(tokens)
            activate = traced_activate(original_activate, (f"{prefix}.{name}" for name in names))
            return forward(tokens, activate)

        return observe

    def measure_into(result, name):
        def hook(_module, inputs, output):
            result[name] = {"input_rms": rms(inputs[0]), "output_rms": rms(output)}

        return hook

    count = features[0].shape[1]
    model.zero_grad(set_to_none=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(
            model, "activate", traced_activate(original_activate, (f"input.{i}" for i in range(count)))
        ))
        for i, block in enumerate(model.blocks):
            prefix = f"block.{i}"
            modules[prefix] = {}
            stack.enter_context(patch.object(block, "forward", measure_block(block, prefix)))
            for name in ("output", "attention_norm"):
                register = getattr(block, name).register_forward_hook
                stack.callback(register(measure_into(modules[prefix], name)).remove)
        stack.callback(batch_norm.register_forward_hook(measure_into(normalization, "fusion")).remove)
        loss = objective(model(*features), labels)
        loss.backward()
    normalization["batches_after"] = batch_norm.num_batches_tracked.item()
    gradients = {
        name: None if parameter.grad is None else parameter.grad.detach().norm().item()
        for name, parameter in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)
    return dict(loss=loss.item(), activations=activations, blocks=modules,
                batch_norm=normalization, gradient_l2=gradients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("archive_seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--updates", default=8, type=int)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    torch.set_num_threads(2)
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    rows = data["rows"]
    audit_rows(rows)
    train = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "train"
                          and r["condition"] == "original"])
    y = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))]

    def batch_inputs(batch):
        return [data[k][batch].to(args.device) for k in FEATURES], y[batch].to(args.device)

    microbatch = order[:8]
    features, labels = batch_inputs(microbatch)
    result = dict(seed=args.seed, input_cache_sha256=digest(args.cache),
                  diagnostic_rows=microbatch.tolist(), by_arm={})
    for arm in ("i1d0", "i1d1", "ann_reference"):
        torch.manual_seed(args.seed)
        model = Detector(integrate=arm.startswith("i1"), discrete=arm == "i1d1",
                         dense_reference=arm == "ann_reference",
                         video_dim=data["video"].shape[-1]).to(args.device)
        model.train()
        # Keep observational forwards from changing the replay's BatchNorm buffers.
        measurements = {"initial": trace(deepcopy(model), features, labels)}
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
        for group in order[:args.updates * 64].split(64):
            optimizer.zero_grad(set_to_none=True)
            for batch in group.split(8):
                inputs, targets = batch_inputs(batch)
                loss = objective(model(*inputs), targets)
                (loss * (len(batch) / len(group))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        measurements[f"after_{args.updates}_updates"] = trace(model, features, labels)
        weights = args.archive_seed / f"{arm}.pt"
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        measurements["archived_weight_sha256"] = digest(weights)
        measurements["archived_eval"] = trace(model.eval(), features, labels)
        result["by_arm"][arm] = measurements
        print(arm, "done", flush=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
