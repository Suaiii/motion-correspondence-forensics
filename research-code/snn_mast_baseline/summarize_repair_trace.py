"""Publish aggregate layer diagnostics without per-clip identifiers."""

import argparse
import json
from pathlib import Path

from run import digest


def summarize(data):
    result = {k: data[k] for k in ("seed", "input_cache_sha256", "lr", "device", "updates")}
    result["arms"] = {}
    for arm, stages in data["by_arm"].items():
        phases = {}
        for stage in ("initial", f"after_{data['updates']}_updates", "archived_eval"):
            trace = stages[stage]
            phases[stage] = {
                "batch_norm": trace["batch_norm"],
                "loss": trace["loss"],
                "layers": [
                    {
                        "attention": trace["activations"][f"block.{i}.attention"],
                        "mlp": trace["activations"][f"block.{i}.mlp_output"],
                        "qkv_grad_l2": trace["gradient_l2"][f"blocks.{i}.qkv.weight"],
                        "fc2_grad_l2": trace["gradient_l2"][f"blocks.{i}.fc2.weight"],
                        "attention_projection_rms": block["output"]["output_rms"],
                        "residual_stream_rms": block["stream_before_attention_rms"],
                    }
                    for i, block in enumerate(trace["blocks"].values())
                ],
            }
        result["arms"][arm] = dict(weights_sha256=stages["archived_weight_sha256"], phases=phases)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    metrics = summarize(json.loads(args.trace.read_text()))
    metrics["trace_sha256"] = digest(args.trace)
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
