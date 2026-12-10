"""Attribute the Q/K/V fixed-threshold recall difference to generator groups."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_experts import read_scores
from run import digest


def evaluate(root):
    seeds = (17, 29, 43)
    hashes, decisions = {}, []
    reference = None
    for seed in seeds:
        seed_decisions = []
        for folder, arm in (("independent_306_v1", "atan"), ("n3_qkv_scale_v1", "i1d1")):
            path = root / folder / f"seed{seed}/{arm}.jsonl"
            keys, scores = read_scores(path)
            if reference is None:
                reference = keys
                cal = np.array([row[2] == "calibration" and row[3] == 0 for row in keys])
                fake = np.array([row[2] == "development_test" and row[3] == 1 for row in keys])
                if (cal.sum(), fake.sum()) != (1000, 8484):
                    raise ValueError("unexpected calibration or evaluation denominator")
            if keys != reference:
                raise ValueError(f"score identities differ: {path}")
            receipt = json.loads(path.with_suffix(".json").read_text())
            cutoffs = [np.sort(scores[cal])[int(np.ceil((1 - alpha) * cal.sum())) - 1]
                       for alpha in (.01, .05)]
            if cutoffs != [receipt["thresholds"][key] for key in ("0.01", "0.05")]:
                raise ValueError(f"calibration thresholds differ: {path}")
            seed_decisions.append(scores[fake, None] > cutoffs)
            hashes[f"{seed}/{arm}"] = digest(path)
        decisions.append(seed_decisions)
    decisions = np.array(decisions)
    generators = np.array([row[4] for row, keep in zip(reference, fake) if keep])
    ancestry = [row[1] for row, keep in zip(reference, fake) if keep]
    if len(set(ancestry)) != len(ancestry):
        raise ValueError("this analysis requires one generated clip per ancestor")
    effects = decisions[:, 1].astype(int) - decisions[:, 0]
    rng = np.random.default_rng(68917)
    groups = {}
    for generator in sorted(set(generators)):
        selected = generators == generator
        count = int(selected.sum())
        delta = effects[:, selected]
        # Within each source, resample the same ancestors for all seeds and thresholds.
        weights = rng.multinomial(count, np.full(count, 1 / count), size=1000)
        sampled = weights @ delta.mean(axis=0) / count
        groups[generator] = dict(
            clips=count, recall_by_seed=decisions[:, :, selected].mean(axis=2).tolist(),
            delta_by_seed=delta.mean(axis=1).tolist(),
            gained_by_seed=(delta == 1).sum(axis=1).tolist(),
            lost_by_seed=(delta == -1).sum(axis=1).tolist(),
            contribution_to_pooled_delta=(delta.sum(axis=1).mean(axis=0) / fake.sum()).tolist(),
            paired_95_interval=np.quantile(sampled, [.025, .975], axis=0).T.tolist(),
        )
    return dict(seeds=seeds, arms=["atan", "discrete_qkv"], targets=[.01, .05],
                generated_ancestors=int(fake.sum()), bootstrap_seed=68917, bootstrap_draws=1000,
                pooled_delta_by_seed=effects.mean(axis=1).tolist(), sources=groups,
                predictions_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.runs), indent=2, allow_nan=False))
