"""Run a matched 2x2 state/quantization intervention on native-frame cache pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import auc
from model import Multispike
from run import audit_rows, digest


ARMS = [(False, False), (False, True), (True, False), (True, True)]
CONTRAST = np.array([[-.5, -.5, .5, .5], [-.5, .5, -.5, .5], [1, -1, -1, 1]])


class Mechanism(nn.Module):
    def __init__(self, integrate, discrete):
        super().__init__()
        self.integrate = integrate
        self.discrete = discrete
        self.encode = nn.Sequential(nn.Conv2d(7, 32, 3, padding=1), nn.GroupNorm(4, 32),
                                    nn.GELU(), nn.Conv2d(32, 32, 1))
        self.readout = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, residual):
        batch, steps = residual.shape[:2]
        projected = self.encode(residual.flatten(0, 1)).unflatten(0, (batch, steps))
        if self.integrate:
            state = torch.zeros_like(projected[:, 0])
            sequence = []
            for step in projected.unbind(1):
                state = step + .5 * state
                sequence.append(state)
            projected = torch.stack(sequence, dim=1)
        # Output quantization cannot change later states. All arms use the same pool.
        activation = Multispike.apply(projected) if self.discrete else projected.clamp(0, 4) / 4
        spatial_mean = activation.mean(dim=(-1, -2))
        spatial_max = activation.amax(dim=(-1, -2))
        pooled = torch.cat((spatial_mean.mean(1), spatial_max.mean(1)), dim=-1)
        return self.readout(pooled).squeeze(-1)


def permute_features(x, generator):
    order = torch.rand((len(x), x.shape[1]), generator=generator).argsort(1)
    return x[torch.arange(len(x))[:, None], order]


def fit(arm, cache, train_ids, y, seed, epochs, device, permuted):
    torch.manual_seed(seed)
    model = Mechanism(*arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    shuffle = torch.Generator().manual_seed(seed)
    orders = torch.Generator().manual_seed(seed + 10000)
    started = perf_counter()
    updates = 0
    for _ in range(epochs):
        for ids in train_ids[torch.randperm(len(train_ids), generator=shuffle)].split(16):
            x = cache[ids]
            if permuted:
                x = permute_features(x, orders)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x.to(device)), y[ids].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
    return model.eval(), updates, perf_counter() - started


@torch.inference_mode()
def predict(model, data, ids, device, permutation_seed=None):
    order = torch.Generator().manual_seed(permutation_seed) if permutation_seed is not None else None
    scores = []
    for chunk in ids.split(16):
        x = data[chunk]
        if order is not None:
            x = permute_features(x, order)
        scores.append(model(x.to(device)).cpu())
    return torch.cat(scores).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    modes = ("dense", "sparse")
    packages = {mode: torch.load(args.cache / f"{mode}.pt", weights_only=True, map_location="cpu")
                for mode in modes}
    rows = packages["dense"]["rows"]
    if rows != packages["sparse"]["rows"]:
        raise ValueError("native pairs differ in their row identities")
    audit_rows(rows)
    y = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    train_ids = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "train"])
    ids = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "development_test"])
    eval_rows = [rows[i] for i in ids.tolist()]
    labels = y[ids].numpy()
    real = labels == 0
    sources = sorted({r["generator"] for r in eval_rows if r["label"] == 1})
    selectors = np.array([real | np.array([r["generator"] == source for r in eval_rows])
                          for source in sources])
    ancestors, assignment = np.unique([r["ancestor_id"] for r in eval_rows], return_inverse=True)
    grouped = [np.flatnonzero(assignment == i) for i in range(len(ancestors))]
    rng = np.random.default_rng(6817)
    bootstrap = [np.concatenate([grouped[i] for i in draw])
                 for draw in rng.integers(len(grouped), size=(args.bootstrap, len(grouped)))]
    full = np.arange(len(ids))
    bootstrap = [ind for ind in bootstrap if all(len(np.unique(labels[ind[mask[ind]]])) == 2 for mask in selectors)]
    if not bootstrap:
        raise ValueError("all ancestor resamples lost at least one source/class")
    args.output.mkdir(parents=True, exist_ok=False)
    raw = {}
    timings = []
    for seed in args.seeds:
        for train_mode in modes:
            for train_permute in (False, True):
                for i, arm in enumerate(ARMS):
                    key = (seed, train_mode, train_permute, i)
                    model, updates, seconds = fit(arm, packages[train_mode]["residual"],
                                                  train_ids, y, seed, args.epochs, args.device, train_permute)
                    timings.append(dict(seed=seed, train_mode=train_mode, train_permute=train_permute,
                                        arm=i, updates=updates, seconds=seconds))
                    torch.save(model.state_dict(), args.output / f"{seed}_{train_mode}_{int(train_permute)}_{i}.pt")
                    for test_mode in modes:
                        cache = packages[test_mode]["residual"]
                        regular = predict(model, cache, ids, args.device)
                        permuted = predict(model, cache, ids, args.device, seed + 20000)
                        if not arm[0]:
                            np.testing.assert_allclose(regular, permuted, rtol=1e-5, atol=1e-6)
                        raw[key + (test_mode, False)] = regular
                        raw[key + (test_mode, True)] = permuted
                    print(timings[-1], flush=True)
    torch.save({str(k): torch.from_numpy(v) for k, v in raw.items()}, args.output / "scores.pt")

    def macro(scores, indices):
        chosen = [indices[mask[indices]] for mask in selectors]
        return np.mean([auc(scores[row[real[row]]].tolist(), scores[row[~real[row]]].tolist())
                        for row in chosen])

    def measure(indices):
        cells = {}
        for train_mode in modes:
            for test_mode in modes:
                for train_p, test_p in ((False, False), (False, True), (True, True)):
                    name = f"{train_mode}:{test_mode}:train_permuted={train_p}:test_permuted={test_p}"
                    arms = np.array([[macro(raw[(seed, train_mode, train_p, i, test_mode, test_p)], indices)
                                      for i in range(4)] for seed in args.seeds])
                    cells[name] = np.concatenate((arms.mean(0), CONTRAST @ arms.mean(0)))
        for name in list(cells):
            if name.startswith("dense:dense:"):
                suffix = name.split(":", 2)[2]
                cells["matched_dense_minus_sparse:" + suffix] = cells[name] - cells["sparse:sparse:" + suffix]
                cells["fixed_dense_weights_dense_minus_sparse:" + suffix] = cells[name] - cells["dense:sparse:" + suffix]
        return cells

    point = measure(full)
    boot = {key: [] for key in point}
    for indices in bootstrap:
        values = measure(indices)
        for name, value in values.items():
            boot[name].append(value)
    metrics = {name: dict(estimate=point[name].tolist(),
                          paired_95_interval=np.quantile(boot[name], [.025, .975], axis=0).tolist())
               for name in point}
    result = dict(seeds=args.seeds, epochs=args.epochs, batch_size=16,
                  minimum_meaningful_macro_auc=0.01, arms=ARMS,
                  fields=["i0d0", "i0d1", "i1d0", "i1d1", "integration", "discretization", "interaction"],
                  bootstrap_seed=6817, bootstrap_replicates=len(bootstrap), evaluation_ancestors=len(ancestors),
                  bootstrap_target="paired ancestor uncertainty conditional on the run seeds",
                  train_n=len(train_ids), evaluation_n=len(ids), sources=sources, timings=timings, results=metrics,
                  cache_sha256={mode: digest(args.cache / f"{mode}.pt") for mode in modes})
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
