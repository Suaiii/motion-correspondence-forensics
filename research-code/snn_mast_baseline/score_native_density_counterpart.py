"""Score one trained native-cohort head on the counterpart density cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run import digest
from train_temporal import make_scoring_model, score_batch, statistic_features


ARMS = ("i0d0", "i0d1", "i1d0", "i1d1", "statistics", "semantic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    data = torch.load(args.cache, weights_only=True, map_location="cpu")
    if args.arm == "statistics":
        data["statistics"] = statistic_features(data["residual"])
    elif args.arm == "semantic":
        data["semantic"] = data["video"]
    model = make_scoring_model(args.arm, data, 2.0).to(args.device)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    indices = torch.tensor([i for i, row in enumerate(data["rows"])
                            if row["split"] != "train"])
    observed = []
    with torch.inference_mode():
        for batch in indices.split(args.batch_size):
            values = score_batch(args.arm, model, data, batch, args.device)
            observed.extend(values.cpu().tolist())
    if not np.isfinite(observed).all():
        raise ValueError("nonfinite counterpart-density scores")
    with args.output.open("x") as stream:
        for index, value in zip(indices.tolist(), observed):
            stream.write(json.dumps(dict(data["rows"][index], logit=value)) + "\n")
    print(json.dumps(dict(arm=args.arm, cache_sha256=digest(args.cache),
                          weights_sha256=digest(args.weights),
                          predictions_sha256=digest(args.output),
                          scored_rows=len(observed)), indent=2), flush=True)


if __name__ == "__main__":
    main()
