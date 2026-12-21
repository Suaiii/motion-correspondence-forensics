"""Evaluate already aligned B scores. This module only consumes in-memory arrays."""

from dataclasses import dataclass

import numpy as np


ARMS = ("i1d1", "i1d0")
DIRECTIONS = ("H", "W")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
METRICS = ("actual_fpr", "seen_recall", "unseen_recall")
CANDIDATE = "Ak_pair_true"
PRIMARY = ("O", "Ak_point", CANDIDATE, "Zk_point", "Zk_pair_true")
NATIVE = ("A56_point", "A56_pair_true", "Z256_point", "Z256_pair_true")
VARIANTS = {"rank2": "twice_rank_threshold", "low": "low_penalty", "high": "high_penalty"}
SENSITIVITY = (*NATIVE, *(f"{rep}_{objective}_{variant}" for variant in VARIANTS
                         for rep in ("Ak", "Zk") for objective in ("point", "pair_true")))


def _pseudo(rep, kind):
    return tuple(f"{rep}_pair_{kind}_{i}" for i in range(5))


STRATIFIED = (*_pseudo("Ak", "pseudo"), *_pseudo("Zk", "pseudo"))
GLOBAL = (*_pseudo("Ak", "global"), *_pseudo("Zk", "global"))


@dataclass
class Resamples:
    dev: np.ndarray
    seed: np.ndarray
    cal: np.ndarray

    @classmethod
    def create(cls, config, n_dev, n_seed, n_cal):
        rng = np.random.default_rng(config["rng_seed"])

        def counts(n):
            return rng.multinomial(n, np.full(n, 1 / n), size=config["draws"]).astype(np.int16)

        return cls(counts(n_dev), counts(n_seed), counts(n_cal))


@dataclass
class Reading:
    # Point arrays are indexed by seed. Draws have already averaged paired seeds.
    primary: dict
    nested: dict
    calibration: list
    hits: np.ndarray
    draws: np.ndarray | None


def _rank_metrics(scores, target):
    """Return fractional equal-FPR recall and the tie-correct unseen AUROC."""
    real, _, unseen = scores
    ordered = np.sort(real)
    mass = target * len(real)
    boundary = ordered[-int(np.ceil(mass))]
    left = np.searchsorted(ordered, boundary, side="left")
    right = np.searchsorted(ordered, boundary, side="right")
    fraction = (mass - (len(real) - right)) / (right - left)
    recall = ((unseen > boundary).sum() + fraction * (unseen == boundary).sum()) / len(unseen)
    below = np.searchsorted(ordered, unseen, side="left")
    at_or_below = np.searchsorted(ordered, unseen, side="right")
    auc = (below.sum() + at_or_below.sum()) / (2 * len(real) * len(unseen))
    return recall, auc


def _resampled_cuts(cal, weights, rank):
    order = np.argsort(cal)[::-1]
    # Most draws reach the rank well within the first two ranks' worth of
    # distinct positions. Fall back to all positions for the remaining draws.
    prefix = order[:2 * rank]
    count = np.cumsum(weights[:, prefix], axis=1, dtype=np.int32)
    found = count[:, -1] >= rank
    positions = prefix[np.argmax(count >= rank, axis=1)]
    if not found.all():
        count = np.cumsum(weights[np.ix_(~found, order)], axis=1, dtype=np.int32)
        positions[~found] = order[np.argmax(count >= rank, axis=1)]
    return cal[positions]


def _weighted_mask(weights, mask):
    size = int(mask.sum())
    if size == 0 or size == len(mask):
        return np.full(len(weights), size, dtype=np.int32)
    return np.einsum("dn,n->d", weights, mask, dtype=np.int32)


def _boot_counts(dev, hits, cal, resamples, rank):
    weights = resamples.dev
    fixed = _weighted_mask(weights, hits)
    if np.all(cal == cal[0]):
        return np.stack((fixed, fixed))
    cuts = _resampled_cuts(cal, resamples.cal, rank)
    always = dev > cuts.max()
    varies = (dev > cuts.min()) & ~always
    recalibrated = fixed if np.array_equal(always, hits) else _weighted_mask(weights, always)
    if varies.any():
        # Only scores within the range of sampled cuts can change decisions.
        recalibrated = recalibrated + np.einsum(
            "dn,dn->d", weights[:, varies], dev[varies] > cuts[:, None], dtype=np.int32)
    return np.stack((fixed, recalibrated))


def _read(cal, dev, direction, n_dev, rank, target, resamples):
    # Reorder H/W into seen/unseen independently for each training direction.
    seen = DIRECTIONS.index(direction) + 1
    dev = dev[:, [0, seen, 3 - seen], :]
    cuts = np.partition(cal, -rank, axis=1)[:, -rank]
    hits = dev > cuts[:, None, None]

    def points(n):
        out = dict(zip(METRICS, hits[:, :, :n].mean(axis=2).T))
        equal_fpr, auc = zip(*(_rank_metrics(row[:, :n], target) for row in dev))
        return dict(out, equal_fpr_unseen_recall=np.asarray(equal_fpr),
                    unseen_auroc=np.asarray(auc))

    calibration = [
        {"cut": float(cut), "ties": int((row == cut).sum()),
         "strictly_above": int((row > cut).sum())}
        for row, cut in zip(cal, cuts)
    ]
    draws = None
    if resamples is not None:
        draws = np.zeros((2, len(resamples.dev)), dtype=np.int32)
        # The shared A heads often have identical rows in every seed block.
        # Collapse computation for exact copies, retaining their seed weights.
        groups = {}
        for seed_index, (cal_row, dev_row) in enumerate(zip(cal, dev[:, 2, :n_dev])):
            key = (cal_row.tobytes(), dev_row.tobytes())
            groups.setdefault(key, []).append(seed_index)
        for indices in groups.values():
            i = indices[0]
            seed_weights = resamples.seed[:, indices].sum(axis=1, dtype=np.int32)
            counts = _boot_counts(dev[i, 2, :n_dev], hits[i, 2, :n_dev], cal[i], resamples, rank)
            draws += counts * seed_weights
        draws = draws / (len(cal) * n_dev)
    return Reading(points(n_dev), points(dev.shape[-1]), calibration, hits, draws)


def _point_report(primary, nested, seeds, calibration=None, exchanges=None):
    def points(values, index=None):
        return {name: float(values[name].mean() if index is None else values[name][index])
                for name in values}

    rows = []
    for index, seed in enumerate(seeds):
        entry = {"seed": seed, "primary": points(primary, index),
                 "nested_993": points(nested, index)}
        if calibration is not None:
            entry["calibration"] = calibration[index]
        if exchanges is not None:
            entry["exchange_vs_O"] = {key: int(value[index]) for key, value in exchanges.items()}
        rows.append(entry)
    result = {"primary": points(primary), "nested_993": points(nested), "per_seed": rows}
    if exchanges is not None:
        result["exchange_vs_O"] = {key: int(value.sum()) for key, value in exchanges.items()}
    return result


def _exchange(reference, candidate, n_dev):
    old, new = reference.hits[:, :, :n_dev], candidate.hits[:, :, :n_dev]
    added = (~old & new).sum(axis=2)
    removed = (old & ~new).sum(axis=2)
    return {"denominator_per_role": np.full(len(old), n_dev),
            "false_positives_added": added[:, 0], "false_positives_removed": removed[:, 0],
            "unseen_misses_recovered": added[:, 2], "unseen_misses_added": removed[:, 2]}


def _weighted_points(terms, readings, panel):
    vectors = [(weight, getattr(readings[key], panel)) for key, weight in terms.items()]
    return {metric: sum(weight * values[metric] for weight, values in vectors)
            for metric in vectors[0][1]}


def _intervals(draws, quantiles):
    bounds = np.quantile(draws, quantiles, axis=1)
    return {
        name: {"unseen_recall": {"ci": bounds[:, i].tolist(),
                                 "bootstrap_mean": float(draws[i].mean())}}
        for i, name in enumerate(("fixed_threshold", "resampled_calibration"))
    }


def _summarize(terms, readings, seeds, quantiles, *, inference=False):
    primary = _weighted_points(terms, readings, "primary")
    nested = _weighted_points(terms, readings, "nested")
    out = _point_report(primary, nested, seeds)
    if inference:
        draws = sum(weight * readings[key].draws for key, weight in terms.items())
        out["bootstrap"] = _intervals(draws, quantiles)
    return out


def _contrasts(readings, seeds, quantiles, pseudo_ok):
    def compare(spec, *, inference):
        # spec keys omit direction. Combine the same draws for the macro.
        def terms(directions):
            return {(arm, d, method): weight / len(directions)
                    for (arm, method), weight in spec.items() for d in directions}

        outputs = {"terms": [{"arm": arm, "method": method, "weight": weight}
                             for (arm, method), weight in spec.items()],
                   "inference_eligible": inference}
        for label, directions in (("H", ("H",)), ("W", ("W",)), ("macro", DIRECTIONS)):
            weights = terms(directions)
            if readings.keys() >= weights.keys():
                outputs[label] = _summarize(weights, readings, seeds, quantiles, inference=inference)
        return outputs

    out = {}
    for arm in ARMS:
        def within(spec, *, inference=True):
            return compare({(arm, method): weight for method, weight in spec.items()},
                           inference=inference)

        out[arm] = grid = {
            "candidate_vs_original": within({CANDIDATE: 1, "O": -1}),
            "representation_point": within({"Ak_point": 1, "Zk_point": -1}),
            "representation_pair": within({CANDIDATE: 1, "Zk_pair_true": -1}),
            "objective_Ak": within({CANDIDATE: 1, "Ak_point": -1}),
            "objective_Zk": within({"Zk_pair_true": 1, "Zk_point": -1}),
            "interaction": within({CANDIDATE: 1, "Ak_point": -1, "Zk_pair_true": -1, "Zk_point": 1}),
            "native_representation_point": within({"A56_point": 1, "Z256_point": -1}, inference=False),
            "native_representation_pair": within({"A56_pair_true": 1, "Z256_pair_true": -1}, inference=False),
            "native_objective_A56": within({"A56_pair_true": 1, "A56_point": -1}, inference=False),
            "native_objective_Z256": within({"Z256_pair_true": 1, "Z256_point": -1}, inference=False),
        }
        for variant, name in VARIANTS.items():
            grid[name] = within({f"Ak_pair_true_{variant}": 1, f"Zk_pair_true_{variant}": -1},
                                inference=False)
            grid[f"{variant}_representation_point"] = within(
                {f"Ak_point_{variant}": 1, f"Zk_point_{variant}": -1}, inference=False)
        for rep in ("Ak", "Zk"):
            grid[f"ancestor_{rep}"] = within(
                {f"{rep}_pair_true": 1, **dict.fromkeys(_pseudo(rep, "pseudo"), -1 / 5)},
                inference=pseudo_ok)
            if not pseudo_ok:
                grid[f"global_{rep}"] = within(
                    {f"{rep}_pair_true": 1, **dict.fromkeys(_pseudo(rep, "global"), -1 / 5)},
                    inference=False)

    discrete, continuous = ARMS
    out["matched_arms"] = {
        "matched_arm_Zk_point": compare({(discrete, "Zk_point"): 1, (continuous, "Zk_point"): -1},
                                       inference=True),
        "matched_arm_Zk_pair": compare({(discrete, "Zk_pair_true"): 1, (continuous, "Zk_pair_true"): -1},
                                      inference=True),
        "matched_arm_Zk_pairing_interaction": compare(
            {(discrete, "Zk_pair_true"): 1, (discrete, "Zk_point"): -1,
             (continuous, "Zk_pair_true"): -1, (continuous, "Zk_point"): 1}, inference=True),
    }
    return out


def _decisions(comparisons, stops, pseudo_ok):
    # Comparisons use proportions. The protocol specifies thresholds in pp.
    # Treat differences within floating point roundoff as ties at a gate.
    tolerance = 1e-12

    def gt(value, limit):
        return {"value": value, "gt": limit, "pass": value is not None and value > limit + tolerance}

    def ge(value, limit):
        return {"value": value, "ge": limit, "pass": value >= limit - tolerance}

    def le(value, limit):
        return {"value": value, "le": limit, "pass": value <= limit + tolerance}

    def gate(checks):
        return {"pass": all(test["pass"] for test in checks.values()), "checks": checks}

    def unseen(contrast, direction="macro", panel="primary", metric="unseen_recall"):
        return contrast.get(direction, {}).get(panel, {}).get(metric)

    def fpr(contrast, rule):
        return {f"{d}_fpr": le(unseen(contrast, d, metric="actual_fpr"),
                               rule["fpr_increase_each_direction_max_pp"] / 100)
                for d in DIRECTIONS}

    def paired_gain(contrast, rule):
        boot = contrast["macro"].get("bootstrap")
        lower = boot["fixed_threshold"]["unseen_recall"]["ci"][0] if boot is not None else None
        return {"fixed_ci_lower": gt(lower, rule["macro_unseen_ci_lower_exclusive_pp"] / 100),
                **{f"{d}_unseen": gt(unseen(contrast, d), rule["unseen_gain_each_direction_exclusive_pp"] / 100)
                   for d in DIRECTIONS}}

    def same_fpr(contrast):
        return unseen(contrast, metric="equal_fpr_unseen_recall")

    deploy = stops["candidate_vs_original_required"]
    candidate = comparisons[deploy["arm"]]["candidate_vs_original"]
    calibrated = candidate["macro"]["bootstrap"]["resampled_calibration"]["unseen_recall"]
    deployment = gate({
        **paired_gain(candidate, deploy), **fpr(candidate, deploy),
        "macro_unseen": ge(unseen(candidate), deploy["macro_unseen_gain_min_pp"] / 100),
        **{f"{d}_seen": ge(unseen(candidate, d, metric="seen_recall"),
                            -deploy["seen_recall_loss_each_direction_max_pp"] / 100)
           for d in DIRECTIONS},
        "equal_fpr": gt(same_fpr(candidate), 0),
        "resampled_calibration": gt(calibrated["bootstrap_mean"], 0),
        "nested_993": gt(unseen(candidate, panel="nested_993"), 0),
    })
    deployment["action"] = "seek_independent_confirmation" if deployment["pass"] else "retain_B4_D"

    representations, pairing, interactions = {}, {}, {}
    rep_rule = stops["representation_pair_required"]
    pair_rule = stops["ancestor_pairing_required"]
    interaction_rule = stops["interaction_required"]
    for arm in ARMS:
        grid = comparisons[arm]
        rep = grid["representation_pair"]
        representations[arm] = gate({
            **paired_gain(rep, rep_rule), **fpr(rep, rep_rule),
            "equal_fpr": gt(same_fpr(rep), 0),
            **{name: gt(unseen(grid[name]), 0)
               for name in ("native_representation_pair", *VARIANTS.values())},
        })
        pair_checks = {"conditioned_coverage": {"value": pseudo_ok, "pass": pseudo_ok}}
        for name in pair_rule["comparisons"]:
            contrast = grid[name]
            pair_checks.update({f"{name}/{key}": value
                                for key, value in paired_gain(contrast, pair_rule).items()})
            pair_checks[f"{name}/equal_fpr"] = gt(
                same_fpr(contrast), pair_rule["equal_fpr_macro_unseen_gain_exclusive_pp"] / 100)
        pairing[arm] = gate(pair_checks)
        pairing[arm]["status"] = ("unresolved_coverage" if not pseudo_ok else
                                  "supported_on_panel" if pairing[arm]["pass"] else "failed")
        interaction = grid["interaction"]
        interactions[arm] = gate({
            "fixed_ci_lower": gt(interaction["macro"]["bootstrap"]["fixed_threshold"]["unseen_recall"]["ci"][0],
                                 interaction_rule["macro_ci_lower_exclusive_pp"] / 100),
            **{f"{d}_unseen": gt(unseen(interaction, d),
                                 interaction_rule["point_estimate_each_direction_exclusive_pp"] / 100)
               for d in DIRECTIONS},
        })

    passed_arms = [arm for arm in ARMS if representations[arm]["pass"]]
    return {"deployment": deployment, "representation_pair": representations,
            "representation_passing_arms": passed_arms,
            "representation_status": ("both_arms" if len(passed_arms) == 2 else
                                      "one_arm_only" if passed_arms else "failed"),
            "ancestor_pairing": pairing, "interaction": interactions,
            "scientific_advancement": {"pass": False, "reason": "independent_controlled_development_required"}}


def evaluate(scores, cfg, pseudo_ok):
    """Return a JSON-ready B evaluation. Rates and contrasts are in proportions.

    Score row orders follow cfg population seeds and the real/H/W role order.
    H and W keys identify training generators, and macro equally weights the two
    directions. Bootstrap CIs for the primary unseen-recall contrasts use the
    same paired draws. The recalibration gate reads the bootstrap mean after
    resampling calibration. The observed point uses the frozen calibration.
    """
    population = cfg["population"]
    if (tuple(population["arms"]) != ARMS
            or tuple(item["train"] for item in population["directions"]) != DIRECTIONS
            or tuple(population["role_order"]) != ROLES):
        raise ValueError("Expected arms i1d1/i1d0, training directions H/W, and dev roles real/H/W")
    if type(pseudo_ok) is not bool:
        raise TypeError("pseudo_ok must be bool")
    seeds = tuple(population["seeds"])
    n_cal = population["calibration_real_count"]
    n_dev = int(population["primary_dev_layout"])
    n_nested = int(population["nested_sensitivity_layout"])
    evaluation = cfg["evaluation"]
    threshold, boot = evaluation["threshold"], evaluation["bootstrap"]
    rank, target = threshold["rank_descending"], threshold["target_fpr"]
    if (not seeds or len(set(seeds)) != len(seeds) or not 0 < n_dev <= n_nested
            or not 1 <= rank <= n_cal or not 0 < target <= 1
            or boot["draws"] < 1 or not 0 < boot["confidence"] < 1):
        raise ValueError("Invalid evaluation population, threshold or bootstrap configuration")
    required_methods = (*PRIMARY, *STRATIFIED) if pseudo_ok else (*PRIMARY, *STRATIFIED, *GLOBAL)
    required = [(arm, direction, method) for arm in ARMS for direction in DIRECTIONS
                for method in required_methods]
    missing = [key for key in required if key not in scores]
    if missing:
        raise ValueError(f"Missing score cells: {missing}")
    for key, (cal, dev) in scores.items():
        arm, direction, method = key
        if arm not in ARMS or direction not in DIRECTIONS or not isinstance(method, str) or not method:
            raise ValueError(f"Invalid score key: {key}")
        for label, values, shape in (("cal", cal, (len(seeds), n_cal)),
                                      ("dev", dev, (len(seeds), len(ROLES), n_nested))):
            if (not isinstance(values, np.ndarray) or values.dtype != np.float64
                    or values.shape != shape or not np.isfinite(values).all()):
                raise ValueError(f"{key} {label} must be finite float64 with shape {shape}")

    resamples = Resamples.create(boot, n_dev, len(seeds), n_cal)
    tail = (1 - boot["confidence"]) / 2
    quantiles = (tail, 1 - tail)
    boot_methods = set((*PRIMARY, *STRATIFIED) if pseudo_ok else PRIMARY)
    readings, methods = {}, {}
    for arm in ARMS:
        methods[arm] = {direction: {} for direction in (*DIRECTIONS, "macro")}
        for direction in DIRECTIONS:
            names = sorted(method for a, d, method in scores if (a, d) == (arm, direction))
            for method in names:
                key = (arm, direction, method)
                reference_key = (ARMS[0], direction, method)
                cal, dev = scores[key]
                if reference_key in readings and all(
                    np.array_equal(first, second) for first, second in zip(scores[key], scores[reference_key])
                ):
                    readings[key] = readings[reference_key]
                else:
                    readings[key] = _read(cal, dev, direction, n_dev, rank, target,
                                          resamples if method in boot_methods else None)
            for method in names:
                value = readings[arm, direction, method]
                out = _point_report(value.primary, value.nested, seeds, value.calibration,
                                    _exchange(readings[arm, direction, "O"], value, n_dev))
                methods[arm][direction][method] = out
        for method in methods[arm]["H"]:
            if method not in methods[arm]["W"]:
                continue
            terms = {(arm, direction, method): 0.5 for direction in DIRECTIONS}
            out = _summarize(terms, readings, seeds, quantiles)
            left, right = (methods[arm][direction][method] for direction in DIRECTIONS)
            out["exchange_vs_O"] = {key: value + right["exchange_vs_O"][key]
                                    for key, value in left["exchange_vs_O"].items()}
            for row, a, b in zip(out["per_seed"], left["per_seed"], right["per_seed"]):
                row["exchange_vs_O"] = {key: value + b["exchange_vs_O"][key]
                                        for key, value in a["exchange_vs_O"].items()}
            methods[arm]["macro"][method] = out
    comparisons = _contrasts(readings, seeds, quantiles, pseudo_ok)
    return {
        "schema_version": 1, "protocol": cfg["id"], "units": "proportion",
        "axes": {"arms": list(ARMS), "directions": population["directions"], "seeds": list(seeds),
                 "primary_ancestors": n_dev, "nested_ancestors": n_nested, "calibration_reals": n_cal},
        "threshold": {"rank_descending": rank, "target_fpr": target, "rule": "strictly_greater"},
        "bootstrap": {"draws": boot["draws"], "rng_seed": boot["rng_seed"],
                      "confidence": boot["confidence"], "interval": "paired_percentile",
                      "resampling_order": ["dev_ancestor", "endpoint_seed", "calibration_real"],
                      "calibration_gate_statistic": "bootstrap_mean", "refit_heads": False},
        "pseudo_ok": pseudo_ok,
        "missing_sensitivity_cells": [list((arm, direction, method))
                                      for arm in ARMS for direction in DIRECTIONS
                                      for method in SENSITIVITY if (arm, direction, method) not in scores],
        "methods": methods, "comparisons": comparisons,
        "decisions": _decisions(comparisons, cfg["stops"], pseudo_ok),
    }
