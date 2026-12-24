"""A-R5 paired operating points, transitions, uncertainty, and promotion gate."""

from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ar5_inputs import B4, load_contract, report, require, sha
from analyze import auc_draws, counts, resampled_cutoff
from b3_evaluate import matched
from b4_protocol import inputs
from readout import read_json


DIRECTIONS = ("H", "W")
ARMS = ("i1d1", "i1d0")
KINDS = ("fpr", "seen", "held")


def endpoint(root, seed, direction, arm, method, snapshot, expected, cal_idx, dev_idx):
    frozen = method == "D"
    cell = (B4 if frozen else root) / "models" / f"{seed}-{direction}-{arm}-{method}"
    scorefile = cell / "scores.npz"
    saved_path = cell / "complete.json"
    saved = read_json(saved_path)
    if frozen:
        require(sha(saved_path) == expected["receipt_sha256"], "D receipt changed")
    else:
        identity = saved["identity"]
        require(identity["commit"] == snapshot["commit"] and identity["config_sha256"] == snapshot["config_sha256"]
                and (identity["seed"], identity["direction"], identity["arm"], identity["method"]) ==
                    (seed, direction, arm, method)
                and saved["roundtrip"] and saved["prediction_max_abs_delta"] == saved["threshold_changes"] == 0,
                f"Training receipt identity: {cell.name}")
    require(saved["steps"] == 612 and saved["visits"] == 38560 and
            saved["initial_sha256"] == expected["initial_sha256"] and
            sha(scorefile) == (expected["scores_sha256"] if frozen else saved["scores_sha256"]) and
            sha(cell / "latest.pt") == (expected["checkpoint_sha256"] if frozen else saved["checkpoint_sha256"]),
            f"Endpoint hashes or budget: {cell.name}")
    with np.load(scorefile, allow_pickle=False) as archive:
        require(np.array_equal(archive["cal_indices"], cal_idx) and np.array_equal(archive["dev_indices"], dev_idx),
                f"A-R5 score index alignment: {cell.name}")
        cal, dev = archive["calibration"], archive["original"]
    require(np.isfinite(cal).all() and np.isfinite(dev).all() and
            [float(np.sort(cal)[-rank]) for rank in (21, 5)] == saved["cutoffs"],
            f"Score or threshold mismatch: {cell.name}")
    return cal, dev, dict(receipt_sha256=sha(saved_path), scores_sha256=sha(scorefile),
                          checkpoint_sha256=sha(cell / "latest.pt"))


def operating(cal, dev, weights, cal_weights):
    n = dev.shape[1]
    values, points = {}, {}
    for alpha, rank in ((.05, 21), (.01, 5)):
        threshold = np.sort(cal)[-rank]
        t = resampled_cutoff(cal, cal_weights, alpha)
        points[str(alpha)] = dict(cutoff=float(threshold), calibration_fp=int(np.count_nonzero(cal > threshold)))
        for scheme, cut in (("fixed", np.full(len(weights), threshold)), ("recalibrated", t)):
            for kind, scores in zip(KINDS, dev, strict=True):
                values[f"{alpha}|{scheme}|{kind}"] = (weights * (scores > cut[:, None])).sum(1) / n
    equal = matched(dev, weights, .05)
    require(np.allclose(equal[:, 0], .05, rtol=0, atol=1e-12), "Equal-FPR interpolation")
    for col, kind in enumerate(KINDS[1:], 1):
        values[f"equal5|{kind}"] = equal[:, col]
        values[f"auroc|{kind}"] = auc_draws(dev[0], dev[col], weights)
    for key, value in values.items():
        points[key] = float(value[0])
    points["auroc|macro"] = (points["auroc|seen"] + points["auroc|held"]) / 2
    return values, points


def transitions(old, new, weights, motion, bins):
    values, counts_out, strata = {}, {}, {}
    for alpha, rank in ((.05, 21), (.01, 5)):
        a = old[1] > np.sort(old[0])[-rank]
        b = new[1] > np.sort(new[0])[-rank]
        for kind, x, y, j in zip(KINDS, a, b, range(3), strict=True):
            for change, mask in (("gains", ~x & y), ("losses", x & ~y)):
                key = f"{alpha}|{kind}|{change}"
                values[key] = (weights * mask).sum(1) / len(mask)
                counts_out[key] = int(mask.sum())
                for metric, levels in motion.items():
                    tier = np.searchsorted(bins[metric], levels[j], side="left")
                    strata[f"{key}|{metric}"] = [
                        dict(n=int((tier == k).sum()), change=int((mask & (tier == k)).sum()))
                        for k in range(3)]
            net = counts_out[f"{alpha}|{kind}|gains"] - counts_out[f"{alpha}|{kind}|losses"]
            require(net == int(y.sum()) - int(x.sum()), "Decision transition arithmetic")
    return values, counts_out, strata


def pack(series, seed_weights):
    result = {}
    for key in series[0]:
        matrix = np.stack([row[key] for row in series], axis=1)
        points = matrix[0]
        draws = (matrix[1:] * seed_weights[1:]).mean(1)
        result[key] = dict(point=float(points.mean()), per_seed=points.tolist(),
                           ci95=np.quantile(draws, [.025, .975]).tolist())
    return result


def subtract(a, b):
    return {key: a[key] - b[key] for key in a}


def screen(protocol, panels):
    rules = protocol["screen_delta_fraction"]
    first = panels["989"]["contrasts"]["aligned-D"]
    secondary = panels["993"]["contrasts"]["aligned-D"]
    held, seen, fpr = (f"0.05|fixed|{kind}" for kind in ("held", "seen", "fpr"))
    macro = first["macro|i1d1"]
    checks = dict(
        held_macro=macro[held]["point"] >= rules["held_macro_min_inclusive"],
        held_directions=all(first[f"{d}|i1d1"][held]["point"] > 0 for d in DIRECTIONS),
        positive_seeds=sum(value > 0 for value in macro[held]["per_seed"]) >= rules["positive_seed_count_min"],
        fpr_directions=all(first[f"{d}|i1d1"][fpr]["point"] <= rules["fpr_each_direction_max_inclusive"]
                           for d in DIRECTIONS),
        seen_macro=macro[seen]["point"] >= rules["seen_macro_min_inclusive"],
        equal_fpr=macro["equal5|held"]["point"] > 0,
        panel993=secondary["macro|i1d1"][held]["point"] > 0,
    )
    result = dict(checks=checks, aligned_pass=all(checks.values()))
    vs = panels["989"]["contrasts"].get("aligned-sham")
    if vs:
        value = vs["macro|i1d1"][held]["point"]
        result.update(control_contrast=value, specific_pass=value > 0,
                      equal_fpr_control_contrast=vs["macro|i1d1"]["equal5|held"]["point"])
    return result


def main(root, stage):
    time = perf_counter()
    config, protocol, reference, _, cfg, _, snapshot = load_contract(root)
    _, indices, panels, _ = inputs(B4, cfg)
    cal_idx = indices["calibration"]
    dev_idx = np.sort(panels["993"].ravel())
    methods = ("D", "aligned", "sham") if stage == "sham" else ("D", "aligned")
    comparisons = [("aligned", "D")] if stage == "aligned" else [("aligned", "D"), ("sham", "D"), ("aligned", "sham")]
    seeds = protocol["seeds"]
    scores, seals = {}, {}
    for key in product(seeds, DIRECTIONS, ARMS, methods):
        seed, direction, arm, method = key
        old = reference["endpoints"][f"{seed}-{direction}-{arm}-D"]
        cal, dev, seal = endpoint(root, *key, snapshot, old, cal_idx, dev_idx)
        scores[key] = cal, dev
        seals["-".join(map(str, key))] = seal
    rng = np.random.default_rng(protocol["bootstrap"]["seed"])
    motions = config["motion_stratification"]
    files = [root / phase / "per-row.json" for phase in ("train", "evaluation")]
    for path in files:
        require(sha(path) == read_json(path.parent / "complete.json")["stats_sha256"], "Motion rows hash")
    train, evaluation = (read_json(path) for path in files)
    bins = {feature: np.quantile([row[feature] for row in train], motions["quantiles"],
                                method=motions["quantile_method"]).tolist() for feature in motions["features"]}
    by_row = {item["row"]: item for item in evaluation}
    results = {}
    for name in ("989", "993"):
        layout = panels[name]
        selection = np.searchsorted(dev_idx, layout)
        require(np.array_equal(dev_idx[selection], layout), f"Panel row alignment {name}")
        n = int(name)
        weights, cal_weights, seed_weights = (counts(rng, size, protocol["bootstrap"]["draws"])
                                             for size in (n, 400, len(seeds)))
        absolute, point_table, changes, transition_draws = {}, {}, {}, {}
        motion_by_direction = {}
        for direction in DIRECTIONS:
            order = [0, 1, 2] if direction == "H" else [0, 2, 1]
            motion_by_direction[direction] = {feature: np.array(
                [[by_row[i][feature] for i in row] for row in layout[order]]) for feature in bins}
        viewed = {}
        for key, (cal, values) in scores.items():
            seed, direction, arm, method = key
            order = [0, 1, 2] if direction == "H" else [0, 2, 1]
            dev = values[selection[order]]
            viewed[key] = cal, dev
            draw, point = operating(cal, dev, weights, cal_weights)
            text_key = f"{seed}-{direction}-{arm}-{method}"
            absolute[key] = draw
            point_table[text_key] = point
            if method == "D":
                historic = reference["panels"][name]["cells"][text_key]
                checks = dict(fpr=point["0.05|fixed|fpr"], seen=point["0.05|fixed|seen"],
                              held=point["0.05|fixed|held"], held_equal_fpr=point["equal5|held"],
                              held_auroc=point["auroc|held"])
                require(max(abs(checks[k] - historic[k]) for k in checks) <= 1e-12,
                        f"B4 D aggregate changed: {name} {text_key}")
        contrasts = {}
        for method, baseline in comparisons:
            label = f"{method}-{baseline}"
            deltas = {}
            for seed, direction, arm in product(seeds, DIRECTIONS, ARMS):
                cell = (seed, direction, arm)
                a, b = (*cell, method), (*cell, baseline)
                deltas[cell] = subtract(absolute[a], absolute[b])
                draw, integers, strata = transitions(viewed[b], viewed[a], weights,
                                                     motion_by_direction[direction], bins)
                changes[f"{seed}-{direction}-{arm}|{label}"] = dict(counts=integers, motion=strata)
                transition_draws[(*cell, label)] = draw
            contrasts[label] = {}
            for table, store in ((deltas, contrasts[label]), (transition_draws, contrasts[label].setdefault("transitions", {}))):
                def for_direction(seed, direction, arm):
                    key = (seed, direction, arm)
                    return table[(*key, label)] if table is transition_draws else table[key]

                for direction, arm in product((*DIRECTIONS, "macro"), (*ARMS, "discrete_excess")):
                    def values(seed, single_arm):
                        if direction != "macro":
                            return for_direction(seed, direction, single_arm)
                        left, right = (for_direction(seed, d, single_arm) for d in DIRECTIONS)
                        return {key: (left[key] + right[key]) / 2 for key in left}
                    collection = [subtract(values(s, ARMS[0]), values(s, ARMS[1])) if arm == "discrete_excess"
                                  else values(s, arm) for s in seeds]
                    store[f"{direction}|{arm}"] = pack(collection, seed_weights)
        absolute_summary = {
            f"{direction}|{arm}|{method}": pack([absolute[seed, direction, arm, method] for seed in seeds], seed_weights)
            for direction, arm, method in product(DIRECTIONS, ARMS, methods)}
        results[name] = dict(points=point_table, absolute=absolute_summary, transitions=changes, contrasts=contrasts)
        print("analyzed", name, stage, flush=True)
    report(root / f"{stage}-analysis.json", dict(commit=snapshot["commit"], config_sha256=snapshot["config_sha256"],
        training_methods=methods, screen=screen(protocol, results), panels=results, motion_boundaries=bins,
        endpoints=seals, bootstrap=protocol["bootstrap"], elapsed=perf_counter() - time))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
