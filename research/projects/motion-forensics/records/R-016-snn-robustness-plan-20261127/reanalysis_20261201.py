"""Reanalyze exposed R-016 measurements without reading media or training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


CRF = {q: f"x264_crf{q}_default" for q in (23, 28, 33, 38)}
PAIRS = (("paired_O", "paired_V"), ("real", "HunyuanVideo"), ("real", "Wan2.1_same_vae"))
BOOTSTRAPS = 3000


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        source = row.get("split_group_id") or row["source_video_id"]
        key = (row["generator"], row["condition"], source)
        if not source or key in rows or "error" in row:
            raise ValueError(f"invalid source or duplicate measurement: {key}")
        rows[key] = row
    return rows


def aligned(rows, groups, conditions):
    groups = [{s for g, c, s in rows if g == group and c == condition}
              for group in groups for condition in conditions]
    if not groups[0] or any(group != groups[0] for group in groups):
        raise ValueError("source sets do not agree across groups or conditions")
    return sorted(groups[0])


def bootstrap(size):
    rng = np.random.default_rng(20261201)
    samples = rng.integers(size, size=(BOOTSTRAPS, size))
    return np.eye(size)[samples].sum(axis=1)


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def values(rows, group, condition, sources, metric):
    result = np.array([metric(rows[group, condition, source]) for source in sources])
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite {group}/{condition}")
    return result


def credit(negative, positive):
    diff = positive[:, None] - negative
    return (diff > 0).astype(float) + 0.5 * (diff == 0)


def off_diagonal(weights, scores):
    scores = scores.copy()
    np.fill_diagonal(scores, 0)
    denom = weights.sum(axis=1) ** 2 - np.square(weights).sum(axis=1)
    valid = denom > 0
    weights = weights[valid]
    return np.einsum("bi,ij,bj->b", weights, scores, weights) / denom[valid]


def auc_summary(negative, positive, weights):
    scores = credit(negative, positive)
    auc = off_diagonal(np.ones((1, len(negative))), scores)[0]
    return dict(source_n=len(negative), auc=float(auc),
                auc_ci=interval(off_diagonal(weights, scores)),
                same_source_direction=float(np.diag(scores).mean()))


def event_drift(rows):
    comparisons = (("original", CRF[23]), (CRF[28], CRF[38]))
    sources = aligned(rows, PAIRS[0], [c for pair in comparisons for c in pair])
    weights = bootstrap(len(sources))
    result = {}
    for start, end in comparisons:
        for readout in ("event", "raw"):
            for channel, index in (("hf", 0), ("chroma", 2), ("absdiff", 3)):
                def metric(row):
                    return row["stats"][readout][index]["mean"]

                o, v = (values(rows, g, end, sources, metric) - values(rows, g, start, sources, metric)
                        for g in PAIRS[0])
                contrast = v - o
                result[f"{start}/{end}/{readout}/{channel}"] = dict(
                    source_n=len(sources), original_drift=float(o.mean()), reconstruction_drift=float(v.mean()),
                    difference=float(contrast.mean()),
                    difference_ci=interval(weights @ contrast / len(sources)),
                )
    return result


def probe(rows):
    result = {"history": {}, "same_history_class": {}}
    for suffix, index, low, high in (("18_28", 1, 23, 28), ("18_38", 2, 33, 38)):
        def metric(row):
            m = row["mse"]
            return np.log(m[0] + 1e-6) - np.log(m[index] + 1e-6)

        for group in sorted({g for g, _, _ in rows}):
            sources = aligned(rows, [group], [CRF[low], CRF[high]])
            negative, positive = (values(rows, group, CRF[c], sources, metric) for c in (low, high))
            result["history"][f"{suffix}/{group}/{low}_{high}"] = auc_summary(
                negative, positive, bootstrap(len(sources)))
        for real, fake in PAIRS:
            sources = aligned(rows, [real, fake], list(CRF.values()))
            for crf, condition in CRF.items():
                negative, positive = (values(rows, g, condition, sources, metric) for g in (real, fake))
                summary = auc_summary(negative, positive, bootstrap(len(sources)))
                summary["absolute_auc"] = max(summary["auc"], 1 - summary["auc"])
                summary["mean_shift"] = float((positive - negative).mean())
                result["same_history_class"][f"{suffix}/{fake}/{crf}"] = summary
    return result


def length_check(short, whole):
    if short.keys() != whole.keys():
        raise ValueError("P7 length variants contain different measurement keys")
    if any(not short[k]["input_sha256"] or short[k]["input_sha256"] != whole[k]["input_sha256"]
           or short[k]["video_id"] != whole[k]["video_id"] for k in short):
        raise ValueError("P7 length variants contain different videos")
    if any(short[k]["p7"]["frames"] > whole[k]["p7"]["frames"] for k in short):
        raise ValueError("short variant contains more frames than the full clip")
    counts = Counter()
    result = {}
    conditions = ["original", *CRF.values()]
    for real, fake in PAIRS:
        sources = aligned(whole, [real, fake], conditions)
        eligible = [s for s in sources if all(whole[g, c, s]["p7"]["frames"] > short[g, c, s]["p7"]["frames"]
                                              for g in (real, fake) for c in conditions)]
        counts[fake] = len(eligible)
        if len(eligible) < 2:
            continue
        weights = bootstrap(len(eligible))
        for condition in conditions:
            for name in ("second_difference_rms", "spatial_residual_centroid"):
                def metric(row):
                    return -row["p7"][name]

                matrices = [credit(*(values(data, group, condition, eligible, metric) for group in (real, fake)))
                            for data in (short, whole)]
                short_auc, whole_auc = (off_diagonal(np.ones((1, len(eligible))), m)[0] for m in matrices)
                result[f"{fake}/{condition}/{name}"] = dict(
                    short_auc=float(short_auc), full_auc=float(whole_auc), delta=float(whole_auc - short_auc),
                    delta_ci=interval(off_diagonal(weights, matrices[1] - matrices[0])),
                )
    return dict(eligible_source_pairs=dict(counts), comparisons=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    names = ("snn_h1_20261128/samples.jsonl", "snn_h3_20261128/responses.jsonl",
             "prelim_p3_p7_20261125/p7_window4over3.jsonl", "prelim_p3_p7_20261125/p7.jsonl")
    paths = [args.runs / name for name in names]
    h1, h3, short, whole = map(load, paths)
    print(json.dumps(dict(
        input_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in zip(names, paths)},
        bootstrap_replicates=BOOTSTRAPS,
        event_drift=event_drift(h1),
        probe=probe(h3),
        length_check=length_check(short, whole),
    ), indent=2))


if __name__ == "__main__":
    main()
