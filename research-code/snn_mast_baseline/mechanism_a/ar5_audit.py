"""Recalculate individual and paired A-R5 decisions from sealed score files."""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ar5_inputs import B4, inventory, load_contract, report, require, sha
from readout import read_json


def rank_auc(real, fake):
    ordered = np.sort(real)
    left = np.searchsorted(ordered, fake, side="left")
    right = np.searchsorted(ordered, fake, side="right")
    return float((left.sum() + right.sum()) / (2 * len(real) * len(fake)))


def equal_five(real, fake):
    """Boundary score and partial tied group at an exact real acceptance mass."""
    seen = sorted(real, reverse=True)
    mass = len(real) / 20
    edge = seen[int(np.ceil(mass)) - 1]
    above = sum(x > edge for x in seen)
    ties = sum(x == edge for x in seen)
    return (sum(fake > edge) + (mass - above) / ties * sum(fake == edge)) / len(fake)


def sample_weights(rng, size, draws):
    return rng.multinomial(size, [1 / size] * size, size=draws).astype(np.int16)


def verify(root, stage):
    start = perf_counter()
    _, protocol, _, shared, cfg, _, snapshot = load_contract(root)
    frozen, split, layouts, _, _, _ = inventory(shared, cfg)
    rows = frozen["rows"]
    source = root / f"{stage}-analysis.json"
    expected = read_json(source)
    require(expected["commit"] == snapshot["commit"], "Statistics source commit")
    methods = expected["training_methods"]
    matrix = tuple(product(protocol["seeds"], protocol["train_sources"], protocol["arms"], methods))
    archive = {}
    for seed, direction, arm, method in matrix:
        label = f"{seed}-{direction}-{arm}-{method}"
        path = (B4 if method == "D" else root) / "models" / label / "scores.npz"
        require(sha(path) == expected["endpoints"][label]["scores_sha256"], f"Audit score digest {label}")
        with np.load(path, allow_pickle=False) as cell:
            ids = cell["dev_indices"].tolist()
            require(len(ids) == len(set(ids)) == 2979 and np.array_equal(cell["cal_indices"], split["calibration"]),
                    f"Audit calibration or development indexing {label}")
            archive[seed, direction, arm, method] = (cell["calibration"].copy(),
                dict(zip(ids, cell["original"], strict=True)))
    max_delta = 0.
    audited_floats = audited_counts = 0

    def check(x, y):
        nonlocal audited_floats, max_delta
        err = abs(float(x) - float(y))
        max_delta = max(max_delta, err)
        require(err <= 1e-12, f"A-R5 independent numerical audit: {x} vs {y}")
        audited_floats += 1

    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    motion = {item["row"]: item for item in read_json(root / "evaluation/per-row.json")}
    for panel in ("989", "993"):
        summary = expected["panels"][panel]
        groups = sorted(set(np.ravel(layouts[panel])))
        ancestors = sorted({rows[i]["ancestor_id"] for i in groups})
        table = {(rows[i]["ancestor_id"], rows[i]["archive_role"]): i for i in groups}
        n = int(panel)
        require(len(ancestors) == n and len(table) == 3*n, "Independent panel reconstruction")
        canonical_ancestors = [rows[index]["ancestor_id"] for index in layouts[panel][0]]
        draws = protocol["bootstrap"]["draws"]
        dev_w = sample_weights(rng, n, draws)
        sample_weights(rng, 400, draws)
        seed_w = sample_weights(rng, len(protocol["seeds"]), draws)
        decisions = {}
        for seed, direction, arm, method in matrix:
            label = f"{seed}-{direction}-{arm}-{method}"
            cell = summary["points"][label]
            cal, dev = archive[seed, direction, arm, method]
            gen = ["HunyuanVideo", "Wan2.1"] if direction == "H" else ["Wan2.1", "HunyuanVideo"]
            ids = [[table[a, role] for a in canonical_ancestors] for role in ("real", *gen)]
            raw = [np.array([dev[i] for i in seq]) for seq in ids]
            decisions[seed, direction, arm, method] = {}
            for alpha, rank in (("0.05", 21), ("0.01", 5)):
                cut = sorted(cal, reverse=True)[rank - 1]
                check(cut, cell[alpha]["cutoff"])
                audited_counts += 1
                require(sum(cal > cut) == cell[alpha]["calibration_fp"], "Independent calibration FP count")
                decisions[seed, direction, arm, method][alpha] = hit = [scores > cut for scores in raw]
                for kind, picked in zip(("fpr", "seen", "held"), hit, strict=True):
                    check(sum(picked) / n, cell[f"{alpha}|fixed|{kind}"])
                    check(sum(picked) / n, cell[f"{alpha}|recalibrated|{kind}"])
            for kind, fake in zip(("seen", "held"), raw[1:], strict=True):
                check(rank_auc(raw[0], fake), cell[f"auroc|{kind}"])
                check(equal_five(raw[0], fake), cell[f"equal5|{kind}"])
            for change in summary["contrasts"]:
                new, old = change.split("-")
                if method != new:
                    continue
                saved = summary["transitions"][f"{seed}-{direction}-{arm}|{change}"]
                base_cal, base_dev = archive[seed, direction, arm, old]
                for alpha, rank in (("0.05", 21), ("0.01", 5)):
                    base_cut = sorted(base_cal, reverse=True)[rank - 1]
                    current = decisions[seed, direction, arm, method][alpha]
                    for kind, seq, after in zip(("fpr", "seen", "held"), ids, current, strict=True):
                        old_hits = {i for i in seq if base_dev[i] > base_cut}
                        new_hits = {i for i, yes in zip(seq, after, strict=True) if yes}
                        for category, changes in (("gains", new_hits - old_hits), ("losses", old_hits - new_hits)):
                            key = f"{alpha}|{kind}|{category}"
                            require(len(changes) == saved["counts"][key], f"Decision transition {label} {key}")
                            audited_counts += 1
                            for field, (low, high) in expected["motion_boundaries"].items():
                                lows = {i for i in seq if motion[i][field] <= low}
                                mids = {i for i in seq if low < motion[i][field] <= high}
                                tiers = [lows, mids, set(seq) - lows - mids]
                                expected_tiers = [dict(n=len(tier), change=len(changes & tier)) for tier in tiers]
                                require(expected_tiers == saved["motion"][f"{key}|{field}"], "Motion strata counts")
                                audited_counts += 6
        # Independent bootstrap of the prespecified operating point and arm interaction.
        for label, targets in summary["contrasts"].items():
            if label == "transitions":
                continue
            new, old = label.split("-")
            for d in (*protocol["train_sources"], "macro"):
                for a in (*protocol["arms"], "discrete_excess"):
                    for role, column in (("fpr", 0), ("seen", 1), ("held", 2)):
                        seeds = []
                        for s in protocol["seeds"]:
                            directions = protocol["train_sources"] if d == "macro" else [d]
                            arms = protocol["arms"] if a == "discrete_excess" else [a]
                            seed_delta = []
                            for direction in directions:
                                aligned = []
                                for arm in arms:
                                    a1, a0 = (decisions[s, direction, arm, method]["0.05"][column]
                                              for method in (new, old))
                                    aligned.append(a1.astype(np.int16) - a0)
                                seed_delta.append(aligned[0] - aligned[1] if len(aligned) == 2 else aligned[0])
                            seeds.append(sum(seed_delta))
                        dsum = np.stack(seeds).T
                        # dsum values are bounded by 4, so the dot product fits int16.
                        divisor = n * len(directions)
                        sims = np.sum(seed_w * (dev_w @ dsum), axis=1) / (divisor * len(seeds))
                        stats = targets[f"{d}|{a}"][f"0.05|fixed|{role}"]
                        check(dsum.sum() / (divisor * len(seeds)), stats["point"])
                        for result, other in zip(np.quantile(sims, [.025, .975]), stats["ci95"], strict=True):
                            check(result, other)
    report(root / f"{stage}-audit.json", dict(status="pass", analysis_sha256=sha(source),
           recomputed_points_and_interval_edges=audited_floats, recomputed_integer_counts=audited_counts,
           max_abs_delta=max_delta, seconds=perf_counter() - start))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
