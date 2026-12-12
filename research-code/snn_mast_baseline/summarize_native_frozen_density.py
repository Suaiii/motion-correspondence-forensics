"""Summarize source-paired dense-versus-sparse scores from frozen heads."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HEADS = ("continuous", "atan", "scaled", "statistics", "semantic", "equal_weight_fusion")
GENERATORS = ("HunyuanVideo", "Wan2.1")


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def auc(real_scores, fake_scores, real_weights=None, fake_weights=None):
    comparison = ((fake_scores[None, :] > real_scores[:, None]).astype(float)
                  + .5 * (fake_scores[None, :] == real_scores[:, None]))
    weights = np.ones_like(comparison)
    if real_weights is not None:
        weights *= real_weights[:, None]
        weights *= fake_weights[None, :]
    return float((comparison * weights).sum() / weights.sum())


def bootstrap_delta(real_dense, fake_dense, real_sparse, fake_sparse,
                    draws, seed):
    if not (len(real_dense) == len(fake_dense) == len(real_sparse) == len(fake_sparse)):
        raise ValueError("paired density rows are not aligned")
    count = len(real_dense)
    dense_pairs = ((fake_dense[None, :] > real_dense[:, None]).astype(float)
                   + .5 * (fake_dense[None, :] == real_dense[:, None]))
    sparse_pairs = ((fake_sparse[None, :] > real_sparse[:, None]).astype(float)
                    + .5 * (fake_sparse[None, :] == real_sparse[:, None]))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=draws)
    denominator = weights.sum(axis=1) ** 2
    dense_auc = (weights @ dense_pairs * weights).sum(axis=1) / denominator
    sparse_auc = (weights @ sparse_pairs * weights).sum(axis=1) / denominator
    delta = sparse_auc - dense_auc
    return delta


def summarize_seed(dense_rows, sparse_rows, draws, training_seed, bootstrap_seed):
    keys = [(row["sample_id"], row["ancestor_id"], row["split"], row["label"],
             row.get("generator"), row.get("real_source")) for row in dense_rows]
    sparse_keys = [(row["sample_id"], row["ancestor_id"], row["split"], row["label"],
                    row.get("generator"), row.get("real_source")) for row in sparse_rows]
    if keys != sparse_keys:
        raise ValueError("dense and sparse rows differ in source identity or order")
    splits = np.asarray([row["split"] for row in dense_rows])
    labels = np.asarray([row["label"] for row in dense_rows], dtype=int)
    ancestors = np.asarray([row["ancestor_id"] for row in dense_rows], dtype=object)
    generators = np.asarray([row.get("generator") or "" for row in dense_rows], dtype=object)
    evaluation = splits == "development_test"
    real = evaluation & (labels == 0)
    fake_by_generator = [evaluation & (labels == 1) & (generators == name)
                         for name in GENERATORS]
    unique_real = ancestors[real]
    if len(unique_real) != 1000 or len(set(unique_real)) != 1000:
        raise ValueError("expected 1000 unique real development-test ancestors")
    if any(not np.array_equal(ancestors[real], ancestors[mask]) for mask in fake_by_generator):
        raise ValueError("real and generated rows are not paired by ancestor")

    result = {}
    for head in HEADS:
        dense = np.asarray([row["scores"][head] for row in dense_rows], dtype=float)
        sparse = np.asarray([row["scores"][head] for row in sparse_rows], dtype=float)
        if not np.isfinite(dense).all() or not np.isfinite(sparse).all():
            raise ValueError(f"nonfinite scores for {head}")
        generator_results = {}
        generator_deltas = []
        for index, name in enumerate(GENERATORS):
            fake = fake_by_generator[index]
            real_dense, fake_dense = dense[real], dense[fake]
            real_sparse, fake_sparse = sparse[real], sparse[fake]
            paired_delta = bootstrap_delta(
                real_dense, fake_dense, real_sparse, fake_sparse, draws,
                bootstrap_seed + HEADS.index(head) * 13)
            generator_deltas.append(paired_delta)
            generator_results[name] = dict(
                dense_auc=auc(real_dense, fake_dense),
                sparse_auc=auc(real_sparse, fake_sparse),
                sparse_minus_dense_95=np.quantile(paired_delta, [.025, .975]).tolist(),
            )
        dense_macro = np.mean([value["dense_auc"] for value in generator_results.values()])
        sparse_macro = np.mean([value["sparse_auc"] for value in generator_results.values()])
        macro_delta = np.mean(generator_deltas, axis=0)
        result[head] = dict(
            dense_macro_auc=float(dense_macro),
            sparse_macro_auc=float(sparse_macro),
            sparse_minus_dense=float(sparse_macro - dense_macro),
            sparse_minus_dense_95=np.quantile(macro_delta, [.025, .975]).tolist(),
            per_generator=generator_results,
        )
    return dict(seed=training_seed, test_ancestors=len(set(ancestors[evaluation])), heads=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_scores", type=Path)
    parser.add_argument("sparse_scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=881216)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dense_all = read_jsonl(args.dense_scores)
    sparse_all = read_jsonl(args.sparse_scores)
    rows = []
    for seed in args.seeds:
        dense = [row for row in dense_all if row["seed"] == seed]
        sparse = [row for row in sparse_all if row["seed"] == seed]
        rows.append(summarize_seed(dense, sparse, args.bootstrap, seed,
                                   args.bootstrap_seed + seed))
    result = dict(
        contrast="same frozen N3 weights scored on source-paired dense and sparse feature caches",
        bootstrap=dict(draws=args.bootstrap, seed_base=args.bootstrap_seed,
                       unit="paired YouTube source ancestor", conditional_on="frozen N3 checkpoints"),
        dense_scores_sha256=digest(args.dense_scores),
        sparse_scores_sha256=digest(args.sparse_scores),
        per_seed=rows,
        raw_predictions_remain_cloud_only=True,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
