"""Separate fixed-weight sampling sensitivity from matched retraining in MAST arms."""

import argparse
import json
from pathlib import Path

import torch

from compare_experts import read_scores
from compare_readouts import ARMS, summarize
from run import audit_rows, digest
from train_temporal import make_scoring_model, score_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dense_training", type=Path)
    parser.add_argument("sparse_training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    dense_path = args.cache / "dense.pt"
    sparse_path = args.cache / "sparse.pt"
    dense = torch.load(dense_path, weights_only=True, map_location="cpu")
    sparse = torch.load(sparse_path, weights_only=True, map_location="cpu")
    rows = dense["rows"]
    audit_rows(rows)
    if rows != sparse["rows"]:
        raise ValueError("paired caches differ in sample identity or row order")
    keys = ("sample_id", "ancestor_id", "split", "label", "generator", "real_source")
    ids = torch.tensor([i for i, row in enumerate(rows) if row["split"] != "train"])
    expected = [tuple(rows[i][key] for key in keys) for i in ids.tolist()]
    cache_hashes = [digest(path) for path in (dense_path, sparse_path)]
    dense_trial = ("dense_dense", args.dense_training, dense)
    sparse_trial = ("sparse_sparse", args.sparse_training, sparse)
    trials = (dense_trial, ("dense_sparse", args.dense_training, sparse),
              sparse_trial, ("sparse_dense", args.sparse_training, dense))
    receipt_keys = ("seed", "updates", "epochs_configured", "batch_size", "accumulation_steps",
                    "lr", "scale", "readout", "bypass_transform")
    receipts = {}
    for arm in ARMS:
        train_runs = {}
        for folder, cache_hash in zip((args.dense_training, args.sparse_training), cache_hashes):
            source = json.loads((folder / f"{arm}.json").read_text())
            if source["cache_sha256"] != cache_hash:
                raise ValueError("checkpoint receipt does not match cache")
            config = {key: source[key] for key in receipt_keys}
            train_runs[folder] = config
        if train_runs[args.dense_training] != train_runs[args.sparse_training]:
            raise ValueError("training budget or model configuration differs across sampling arms")
        receipts[arm] = train_runs[args.dense_training]
    args.output.mkdir(parents=True, exist_ok=False)
    weights = {}
    with torch.inference_mode():
        for name, folder, package in trials:
            (args.output / name).mkdir()
            for arm in ARMS:
                source = folder / f"{arm}.jsonl"
                written = args.output / name / source.name
                if read_scores(source)[0] != expected:
                    raise ValueError("training predictions do not match paired cache identities")
                if name in ("dense_dense", "sparse_sparse"):
                    written.symlink_to(source.resolve(strict=True))
                    continue
                checkpoint = folder / f"{arm}.pt"
                config = receipts[arm]
                model = make_scoring_model(arm, package, config["scale"], readout=config["readout"],
                                           bypass_transform=config["bypass_transform"])
                model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
                model.to(args.device).eval()
                scores = torch.cat([score_batch(arm, model, package, batch, args.device).cpu()
                                    for batch in ids.split(8)])
                with written.open("x") as f:
                    for i, score in zip(ids.tolist(), scores.tolist()):
                        f.write(json.dumps(dict(rows[i], logit=score), allow_nan=False) + "\n")
                weights[f"{name}/{arm}"] = digest(checkpoint)
    summary = args.output / "paired_metrics.json"
    summarize(args.output, summary, 1000, trial_names=tuple(x[0] for x in trials),
              comparisons={"matched_density_effect": ("dense_dense", "sparse_sparse"),
                           "fixed_dense_weight_effect": ("dense_dense", "dense_sparse"),
                           "fixed_sparse_weight_effect": ("sparse_dense", "sparse_sparse")})
    with (args.output / "inputs.json").open("x") as f:
        json.dump(dict(cache_sha256=cache_hashes, cross_score_weights_sha256=weights,
                       configuration=receipts), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
