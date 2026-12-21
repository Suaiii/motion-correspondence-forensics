"""Independent A-R5 v2 score audit. No model or project evaluation imports.

The caller supplies scores keyed by global row, verified panel rows and the
frozen report to compare. Only aggregated counts and discrepancies are returned.
"""

from itertools import product

import numpy as np


SEEDS = (101, 103, 107)
ARMS = ("i1d1", "i1d0")
DIRS = ("H", "W")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
METRICS = ("fpr", "seen", "held")
TARGETS = (("0.05", 21), ("0.01", 5))


def check(ok, label):
    if not ok:
        raise ValueError(label)


class Comparisons:
    def __init__(self):
        self.counts = self.floats = 0
        self.max_error = 0.

    def match(self, got, expected, key, integer=False):
        x, y = np.asarray(got), np.asarray(expected)
        check(x.shape == y.shape, f"shape {key}")
        if integer:
            check(np.array_equal(x, y), f"integer mismatch {key}: {x} vs {y}")
            self.counts += x.size
        else:
            error = float(np.max(np.abs(x - y)))
            check(error <= 1e-12, f"absolute error {error} in {key}")
            self.max_error = max(self.max_error, error)
            self.floats += x.size


def multiplicities(rng, n):
    draws = rng.multinomial(n, [1 / n] * n, size=4000)
    return np.vstack((np.ones(n, dtype=np.int32), draws)).astype(np.int32)


def descending_rank(values, weights, rank):
    # Ascending weighted quantile. The cumulative mass at the chosen score
    # must be at least n-rank+1, even with zero or repeated bootstrap rows.
    order = np.argsort(values)
    mass = weights[:, order].cumsum(1, dtype=np.int32)
    return values[order[(mass <= len(values) - rank).sum(axis=1)]]


def hits(scores, weights, threshold):
    return (weights * (scores > threshold[:, None])).sum(1)


def concordance(real, fake, weights):
    """P(fake > real) + half the ties from the weighted real CDF."""
    order = np.argsort(real)
    lo = np.searchsorted(real[order], fake, side="left")
    hi = np.searchsorted(real[order], fake, side="right")
    credit = []
    for start in range(0, len(weights), 128):
        w = weights[start:start + 128]
        cdf = np.zeros((len(w), len(real) + 1), dtype=np.int32)
        np.cumsum(w[:, order], axis=1, out=cdf[:, 1:])
        credit.append(((cdf[:, lo] + cdf[:, hi]) * w).sum(axis=1))
    return np.concatenate(credit) / (2 * len(real)**2)


def cell_metrics(cal, scores, w, cw, target, checks):
    n = len(scores[0])
    values, decisions = {}, {}
    for alpha, rank in TARGETS:
        threshold = sorted(cal, reverse=True)[rank - 1]
        checks.match(threshold, target[alpha]["cutoff"], alpha)
        checks.match(sum(cal > threshold), target[alpha]["calibration_fp"], alpha, True)
        bootstrap_cut = descending_rank(cal, cw, rank)
        for k, s in zip(METRICS, scores, strict=True):
            decisions[alpha, k] = s > threshold
            values[f"{alpha}|fixed|{k}"] = (w @ decisions[alpha, k].astype(np.int32)) / n
            values[f"{alpha}|recalibrated|{k}"] = hits(s, w, bootstrap_cut) / n

    # An interpolated decision accepts all scores strictly above the boundary
    # and only the necessary fraction of the entire boundary tie group.
    real = scores[0]
    boundary = descending_rank(real, w, (n + 19) // 20)
    mass_above = hits(real, w, boundary)
    tied = (w * (real == boundary[:, None])).sum(axis=1)
    fraction = (n / 20 - mass_above) / tied
    check(np.all((fraction >= 0) & (fraction <= 1)), "interpolation weight")
    for k, fake in zip(METRICS[1:], scores[1:], strict=True):
        accepted = hits(fake, w, boundary)
        partial = (w * (fake == boundary[:, None])).sum(axis=1) * fraction
        values["equal5|" + k] = (accepted + partial) / n
        values["auroc|" + k] = concordance(real, fake, w)
    for key, array in values.items():
        checks.match(array[0], target[key], key)
    checks.match((values["auroc|held"][0] + values["auroc|seen"][0]) / 2,
                 target["auroc|macro"], "macro AUROC")
    return values, decisions


def exchanges(before, after, row_ids, w, strata, target, checks):
    values = {}
    for (alpha, kind), old in before.items():
        ids = row_ids[METRICS.index(kind)]
        new = after[alpha, kind]
        for change, mask in (("gains", new & ~old), ("losses", old & ~new)):
            key = f"{alpha}|{kind}|{change}"
            checks.match(mask.sum(), target["counts"][key], key, True)
            values[key] = (w @ mask.astype(np.int32)) / len(ids)
            for metric, by_row in strata.items():
                bins = np.array([by_row[i] for i in ids])
                expected = target["motion"][key + "|" + metric]
                for j, tier in enumerate(expected):
                    checks.match([(bins == j).sum(), ((bins == j) & mask).sum()],
                                 [tier["n"], tier["change"]], (key, metric, j), True)
    return values


def compare_draws(cells, seed_w, direction, arm, target, checks):
    # Each column is a whole seed, with both directions and arms paired
    # within every ancestor draw before applying any seed multiplicities.
    directions = DIRS if direction == "macro" else (direction,)
    arms = ARMS if arm == "discrete_excess" else (arm,)
    keys = set(cells[SEEDS[0], directions[0], arms[0]])
    check(set(target) == keys, f"missing metrics {direction} {arm}")
    for k in keys:
        group = np.zeros(seed_w.shape)
        for i, seed in enumerate(SEEDS):
            for d in directions:
                for a, sign in zip(arms, (1, -1)):
                    group[:, i] += sign * cells[seed, d, a][k] / len(directions)
        result = (group * seed_w).sum(axis=1) / len(SEEDS)
        checks.match(group[0], target[k]["per_seed"], k)
        checks.match(result[0], target[k]["point"], k)
        checks.match(np.percentile(result[1:], [2.5, 97.5]), target[k]["ci95"], k)


def gate(nets, equal):
    """Integer decision differences before division, including strict signs."""
    held = nets[989, "held"]
    return dict(held_macro=100 * held.sum() >= 2 * 989 * 6,
                held_directions=min(held.sum(axis=0)) > 0,
                positive_seeds=sum(held.sum(axis=1) > 0) >= 2,
                fpr_directions=200 * max(nets[989, "fpr"].sum(axis=0)) <= 989 * 3,
                seen_macro=100 * nets[989, "seen"].sum() >= -2 * 989 * 6,
                equal_fpr=equal > 0, panel993=nets[993, "held"].sum() > 0)


def verify(scores, views, panels, motion, expected):
    checks = Comparisons()
    train = [v for i, v in motion.items() if views[i]["split"] == "train"]
    strata = {}
    for field in ("raw_mae", "mean_displacement"):
        lo, hi = np.percentile([x[field] for x in train], [100 / 3, 200 / 3])
        checks.match([lo, hi], expected["motion_boundaries"][field], field)
        strata[field] = {i: int(x[field] > lo) + int(x[field] > hi) for i, x in motion.items()}
    rng = np.random.default_rng(5107103)
    nets, equal = {}, 0.
    for n in (989, 993):
        for metric in METRICS:
            nets[n, metric] = np.zeros((3, 2), dtype=np.int64)
        panel = expected["panels"][str(n)]
        lookup = {(views[i]["ancestor_id"], views[i]["role"]): i for i in panels[n]}
        groups = sorted({a for a, _ in lookup})
        check(len(groups) == n and len(lookup) == n * 3, f"triplets {n}")
        w, cw, sw = (multiplicities(rng, size) for size in (n, 400, 3))
        levels = {"D": {}, "aligned": {}}
        diff, changes = {}, {}
        for cell in product(SEEDS, DIRS, ARMS):
            s, d, a = cell
            label = f"{s}-{d}-{a}"
            roles = ROLES if d == "H" else (ROLES[0], ROLES[2], ROLES[1])
            ids = [[lookup[group, role] for group in groups] for role in roles]
            decisions = {}
            for method in levels:
                name = f"{label}-{method}"
                cal, by_row = scores[name]
                arrays = [np.array([by_row[i] for i in row]) for row in ids]
                levels[method][cell], decisions[method] = cell_metrics(
                    cal, arrays, w, cw, panel["points"][name], checks)
            before, after = decisions["D"], decisions["aligned"]
            changes[cell] = exchanges(before, after, ids, w, strata,
                                      panel["transitions"][label + "|aligned-D"], checks)
            diff[cell] = {k: x - levels["D"][cell][k] for k, x in levels["aligned"][cell].items()}
            if a == "i1d1":
                for metric in METRICS:
                    k = "0.05", metric
                    nets[n, metric][SEEDS.index(s), DIRS.index(d)] = after[k].sum() - before[k].sum()
                if n == 989:
                    equal += diff[cell]["equal5|held"][0]
        for d, a, method in product(DIRS, ARMS, levels):
            compare_draws(levels[method], sw, d, a, panel["absolute"][f"{d}|{a}|{method}"], checks)
        paired = panel["contrasts"]["aligned-D"]
        for d, a in product((*DIRS, "macro"), (*ARMS, "discrete_excess")):
            compare_draws(diff, sw, d, a, paired[f"{d}|{a}"], checks)
            compare_draws(changes, sw, d, a, paired["transitions"][f"{d}|{a}"], checks)
    flags = {k: bool(v) for k, v in gate(nets, equal).items()}
    check(flags == expected["screen"]["checks"] and all(flags.values()) == expected["screen"]["aligned_pass"],
          "screen mismatch")
    return dict(status="pass", comparisons=vars(checks), screen=flags, aligned_pass=all(flags.values()),
                net_i1d1_5pct_by_seed_then_train={f"{n}|{k}": v.tolist() for (n, k), v in nets.items()})
