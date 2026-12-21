"""Read-only CPU replay of HEAD_B. Invoke from the execution project root."""

import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import sys
from zipfile import BadZipFile


# Set these before loading either numerical library.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np


ARMS = ("i1d1", "i1d0")
DIRECTIONS = ("H", "W")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
METHODS = ("O", "Ak_point", "Ak_pair_true", "Zk_point", "Zk_pair_true")
HEX_SHA = re.compile(r"[0-9a-f]{64}")


class AuditError(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise AuditError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(path, expected):
    check(isinstance(expected, str) and HEX_SHA.fullmatch(expected),
          f"Invalid expected SHA-256: {path}")
    actual = digest(path)
    check(actual == expected, f"SHA-256 mismatch: {path}")
    return actual


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def row_digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def indices_of(values, shape, limit, label):
    ids = np.asarray(values)
    check(ids.shape == shape and ids.dtype.kind in "iu", f"Index shape/type: {label}")
    check(ids.min() >= 0 and ids.max() < limit and np.unique(ids).size == ids.size,
          f"Duplicate or out-of-bounds index: {label}")
    return ids.astype(np.intp)


def join_rows(rows, inputs, pop):
    ncal = pop["calibration_real_count"]
    ntrain = pop["train_ancestors_per_direction"]
    cal = indices_of(inputs["cal"], (ncal,), len(rows), "calibration")
    dev = indices_of(inputs["dev"], (3 * 993,), len(rows), "development")
    main, nested = (
        indices_of(inputs["layouts"][str(n)], (3, n), len(rows), f"layout {n}")
        for n in (989, 993)
    )
    check(set(dev.tolist()) == set(nested.ravel().tolist()), "B6 heldout/layout membership")
    main_columns = set(map(tuple, main.T))
    tail = np.array([i for i, col in enumerate(nested.T) if tuple(col) not in main_columns])
    check(tail.shape == (4,) and main_columns.issubset(set(map(tuple, nested.T))),
          "989 is not nested as complete triplets in 993")
    layout = np.column_stack((main, nested[:, tail]))
    dev_by_id = {idx: pos for pos, idx in enumerate(dev)}
    position = np.array([[dev_by_id[idx] for idx in role] for role in layout])

    def ancestors(ids, split, role):
        found = {}
        for idx in ids:
            row = rows[idx]
            check(row["split"] == split and row["archive_role"] == role
                  and row["label"] == int(role != "real"), f"Split/role/label at row {idx}")
            ancestor = row["ancestor_id"]
            check(isinstance(ancestor, str) and ancestor.strip() and ancestor not in found,
                  f"Missing or repeated ancestry: {split}/{role}")
            found[ancestor] = idx
        return found

    ancestors(cal, "calibration", "real")
    dev_ancestors = [list(ancestors(ids, "development_test", role))
                     for role, ids in zip(ROLES, layout, strict=True)]
    check(dev_ancestors[0] == dev_ancestors[1] == dev_ancestors[2], "Dev triplet ancestry")
    train = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    training = {role: ancestors((i for i in train if rows[i]["archive_role"] == role),
                                "train", role) for role in ROLES}
    check(len(train) == 3 * ntrain and len(training["real"]) == ntrain
          and all(m.keys() == training["real"].keys() for m in training.values()),
          "Training pool is not one real/H/W triplet per ancestor")
    pools = {}
    for direction, role in zip(DIRECTIONS, ROLES[1:], strict=True):
        real, fake = [[training[r][a] for a in sorted(training["real"])] for r in ("real", role)]
        ordered = np.sort(real + fake)
        locations = {idx: i for i, idx in enumerate(ordered)}
        pools[direction] = {
            "rows": ordered, "labels": np.array([rows[i]["label"] for i in ordered]),
            "real": np.array([locations[i] for i in real]),
            "fake": np.array([locations[i] for i in fake]),
        }

    seen_samples = set()
    split_for = {"ancestor_id": {}, "expected_sha256": {}}
    for split, ids in (("train", train), ("calibration", cal), ("development_test", dev)):
        for idx in ids:
            row = rows[idx]
            sample, media = row["sample_id"], row["expected_sha256"]
            check(isinstance(sample, str) and sample.strip() and sample not in seen_samples,
                  f"Missing or repeated sample_id at row {idx}")
            check(isinstance(media, str) and HEX_SHA.fullmatch(media), f"Media hash at row {idx}")
            seen_samples.add(sample)
            for key, mapping in split_for.items():
                check(mapping.setdefault(row[key], split) == split, f"Cross-split {key} overlap")
    return cal, dev, layout, position, pools


def amplitude(grid, ids):
    chunks = []
    for start in range(0, len(ids), 48):
        batch = grid[ids[start:start + 48]]
        check(np.isfinite(batch).all(), "Nonfinite input residual")
        frames = batch[:, 2:].astype(np.float64).reshape(-1, 6, 7, 196)
        mean = frames.mean(axis=-1, keepdims=True)
        centered = frames - mean
        sigma = np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True))
        standard = centered / np.maximum(sigma, 1e-8)
        moments = np.concatenate((mean[..., 0], sigma[..., 0],
                                  np.mean(standard ** 3, axis=-1),
                                  np.mean(standard ** 4, axis=-1)), axis=-1)
        chunks.append(np.concatenate((moments.mean(axis=1), moments.std(axis=1)), axis=1))
    return np.concatenate(chunks)


def activation(data, key, shape):
    value = data[key]
    check(value.dtype == np.float32 and value.shape == shape and np.isfinite(value).all(),
          f"Invalid B6 activation {key} (expected FP32 {shape})")
    return value


def exact(a, b, label):
    check(np.array_equal(a, b), label)


def stage_arrays(folder, label, source, source_hash, item, stage, groups, provenance):
    receipt = read_json(folder / f"{stage}.json")
    for key in ("commit", "config_sha256"):
        check(receipt[key] == source[key], f"{label}: {stage} {key}")
    check(receipt["cell"] == label and receipt["input_sha256"] == source_hash
          and receipt["checkpoint_sha256"] == item["checkpoint_sha256"],
          f"{label}: {stage} identity")
    path = folder / f"{stage}.npz"
    provenance.append(seal(path, receipt["data_sha256"]))
    scores = {}
    with np.load(path, allow_pickle=False) as data:
        for suffix, ids in groups.items():
            index_key = f"{suffix[1:]}_indices" if suffix else "indices"
            exact(data[index_key], ids, f"{label}: {index_key} order")
            for head in ("P", "Z", "O"):
                shape = (len(ids),) if head == "O" else (len(ids), 256)
                value = activation(data, head + suffix, shape)
                if head != "P":
                    scores[head + suffix] = value
    return scores, receipt


def load_b4(cfg, label, seed, direction, arm, item, cal, dev, held, check_rank):
    folder = Path(cfg["root"]) / "models" / label
    old = read_json(folder / "complete.json")
    fields = {
        "seed": seed, "direction": direction, "arm": arm, "regime": "D",
        "view_order": "original-only", "short_visits": 0, "config_sha256": cfg["config_sha256"],
        "steps": cfg["steps"], "visits": cfg["visits"], "scores_sha256": item["scores_sha256"],
        "checkpoint_sha256": item["checkpoint_sha256"], "cutoffs": item["cutoffs"],
    }
    check(all(old[k] == value for k, value in fields.items()), f"{label}: B4 endpoint identity")
    schedule_path = folder / "schedule.json"
    seal(schedule_path, item["schedule_sha256"])
    schedule = read_json(schedule_path)
    visits = schedule["visits_by_row"]
    check(all(schedule[k] == old[k] for k in ("seed", "direction", "arm", "regime",
                                              "config_sha256", "view_order", "order", "lr"))
          and schedule["order_sha256"] == old["order"] and not schedule["short_by_row"]
          and sorted(map(int, visits)) == item["train"]
          and all(isinstance(v, int) and v > 0 for v in visits.values())
          and sum(visits.values()) == old["visits"], f"{label}: B4 training ledger")
    scores = folder / "scores.npz"
    seal(scores, item["scores_sha256"])
    with np.load(scores, allow_pickle=False) as saved:
        for ids, idx, original, suffix in ((cal, "cal_indices", "calibration", "cal"),
                                           (dev, "dev_indices", "original", "dev")):
            exact(saved[idx], ids, f"{label}: B4 {idx}")
            exact(saved[original], held[f"O_{suffix}"], f"{label}: original B4 logits {suffix}")
    check(cutoff(held["O_cal"], check_rank) == old["cutoffs"][0],
          f"{label}: original B4 5% cutoff")
    return old["order"], old["lr"], visits


def spectrum(raw, cfg):
    x = raw.astype(np.float64, copy=False)
    mean = x.mean(axis=0)
    _, values, basis = np.linalg.svd(x - mean, full_matrices=False)
    n, p = x.shape
    tau = max(cfg["absolute_rms_floor"] * math.sqrt(n), cfg["relative_floor"] * values[0],
              cfg["roundoff_multiplier"] * np.finfo(raw.dtype).eps * math.sqrt(n * p)
              * np.max(np.abs(x)))
    ranks = [int(np.count_nonzero(values > factor * tau))
             for factor in (1, cfg["rank_threshold_sensitivity_multiplier"])]
    return mean, values, basis, float(tau), ranks


def describe_spectrum(fitted, widths):
    _, values, _, tau, ranks = fitted
    energy = np.square(values)
    return {
        "sigma_1_to_26": values[:26].tolist(), "spectrum_width": len(values),
        "total_variance_n_times": float(energy.sum()), "tau": tau, "ranks": ranks,
        "retained_fraction": [float(energy[:k].sum() / energy.sum()) for k in widths],
    }


def logistic_fit(margins, penalty, paired):
    """Solve via accelerated gradient and independently verify stationarity.

    After global scaling the point design has squared spectral norm <= n.
    For pairs, ||fake-real||^2 <= 2(||fake||^2+||real||^2) in each direction,
    and n is twice the pair count. These bounds give a fixed step size.
    """
    mu = 2 * penalty
    lipschitz = (1.0 if paired else 0.25) + mu
    rate = math.sqrt(mu / lipschitz)
    momentum = (1 - rate) / (1 + rate)
    weights = np.zeros(margins.shape[1])
    extrapolated = weights.copy()

    def derivative(w):
        signed_score = margins @ w
        probability = np.exp(-np.logaddexp(0, signed_score))
        return mu * w - (probability @ margins) / len(margins)

    for step in range(1, 3501):
        candidate = extrapolated - derivative(extrapolated) / lipschitz
        if step % 5 == 0:
            gradient = derivative(candidate)
            inf_norm = float(np.max(np.abs(gradient)))
            if inf_norm <= 2e-12:
                error_bound = float(np.linalg.norm(gradient) / mu)
                return candidate, (step, inf_norm, error_bound)
        extrapolated = candidate + momentum * (candidate - weights)
        weights = candidate
    raise AuditError(f"Independent fit did not converge (penalty {penalty}, pair {paired})")


def refit(train, cal, dev, fitted, widths, pool, penalty, alternative):
    mean, sigma, basis, _, _ = fitted
    scale = sigma[0] / math.sqrt(len(train))
    matrices = [x - mean for x in (train, cal, dev)]
    result, fit_stats = {}, []
    modes = (("", widths[0], penalty, (False, True)),
             ("native", None, penalty, (True,)),
             ("rank2", widths[1], penalty, (True,)),
             ("low", widths[0], alternative[0], (True,)),
             ("high", widths[0], alternative[1], (True,)))
    for name, k, alpha, objectives in modes:
        if k == 0:
            continue
        if name == "rank2" and k == widths[0]:
            result[(name, "pair_true")] = result[("", "pair_true")]
            continue
        projected = matrices if k is None else [a @ basis[:k].T for a in matrices]
        x, c, d = (a / scale for a in projected)
        for pair in objectives:
            target = x[pool["fake"]] - x[pool["real"]] if pair else x * (2 * pool["labels"][:, None] - 1)
            weights, diagnostics = logistic_fit(target, alpha, pair)
            fit_stats.append(diagnostics)
            result[(name, "pair_true" if pair else "point")] = (c @ weights, d @ weights)
    return result, fit_stats


def cutoff(cal, rank):
    return np.partition(cal, cal.shape[-1] - rank, axis=-1)[..., -rank]


def point_values(cal, dev, seen, rank, target):
    """Score arrays have seed and role axes in that order."""
    cuts = cutoff(cal, rank)
    hit = dev > cuts[:, None, None]
    unseen = 3 - seen
    equal, auc = [], []
    for real, fake in zip(dev[:, 0], dev[:, unseen], strict=True):
        budget = target * len(real)
        edge = np.sort(real)[-math.ceil(budget)]
        portion = (budget - np.count_nonzero(real > edge)) / np.count_nonzero(real == edge)
        equal.append(np.mean(fake > edge) + portion * np.mean(fake == edge))
        ordered = np.sort(real)
        auc.append((np.searchsorted(ordered, fake, "left").sum()
                    + np.searchsorted(ordered, fake, "right").sum()) / (2 * len(real) * len(fake)))
    metrics = np.column_stack((hit[:, 0].mean(axis=1), hit[:, seen].mean(axis=1),
                               hit[:, unseen].mean(axis=1), equal, auc))
    return metrics, hit, cuts


def interval(samples, confidence):
    q = (1 - confidence) / 2
    return np.quantile(samples, [q, 1 - q]).tolist()


def redraws(evaluation, seeds):
    boot = evaluation["bootstrap"]
    rng = np.random.default_rng(boot["rng_seed"])
    return tuple(rng.multinomial(n, np.full(n, 1 / n), size=boot["draws"])
                 for n in (989, seeds, 400))


def fixed_draws(hit_by_seed, dev_counts, seed_counts):
    # Float matrix multiplication is exact for these small integer counts.
    by_seed = dev_counts @ hit_by_seed.T
    return np.sum(by_seed * seed_counts, axis=1) / (dev_counts.shape[1] * seed_counts.shape[1])


def redrawn_threshold_rates(cal, unseen, dev_counts, seed_counts, cal_counts, rank):
    total = np.zeros(len(seed_counts))
    for i, (c, d) in enumerate(zip(cal, unseen, strict=True)):
        order = np.argsort(-c, kind="stable")
        cut = c[order[(cal_counts[:, order].cumsum(axis=1) < rank).sum(axis=1)]]
        for start in range(0, len(total), 256):
            part = slice(start, start + 256)
            hits = np.sum((d > cut[part, None]) * dev_counts[part], axis=1)
            total[part] += hits * seed_counts[part, i]
    return total / (dev_counts.shape[1] * seed_counts.shape[1])


def load_and_refit(cfg, root, source, source_hash, grid, rows, cells):
    pop = cfg["population"]
    cal, dev, layout, position, pools = join_rows(rows, source, pop)
    design = cfg["design"]
    pre = design["preprocessing"]
    head = design["head"]
    penalty = head["penalty_coefficient"]
    alternatives = head["penalty_sensitivity_coefficients"]
    rank = cfg["evaluation"]["threshold"]["rank_descending"]
    b4 = cfg["sources"].get("b4")
    labels = [f"{seed}-{direction}-{arm}-D" for seed, direction, arm in cells]
    check(set(source["models"]) == set(labels), "B6 endpoint population")
    b5_inputs = root.parent / "b5_transfer_diagnosis_v3" / "inputs.json"
    b5_hash = None
    if b5_inputs.is_file():
        b5_hash = seal(b5_inputs, source["b5_inputs_sha256"])
        witness = read_json(b5_inputs)
        check(all(witness[key] == source[key] for key in ("cal", "dev", "layouts"))
              and tuple(witness["layout_roles"]) == ROLES, "B5/B6 row layout disagreement")
        check(all(witness["ancestors"][str(idx)] == rows[idx]["ancestor_id"]
                  and witness["samples"][str(idx)] == rows[idx]["sample_id"] for idx in dev),
              "B5/dense sample or ancestor disagreement")
    if b4:
        weight_list = "".join(source["models"][name]["checkpoint_sha256"] for name in labels)
        check(hashlib.sha256(weight_list.encode("ascii")).hexdigest() == source["weight_sha256"]
              == b4["weight_digest"], "Pinned B4 checkpoint digest list")
        b4_doc = (Path(b4["root"]) / "research/records/2026-12-04-snn-propagation"
                  / "optimization-b/B4_CONFIG.json")
        seal(b4_doc, b4["config_sha256"])
        check(read_json(b4_doc)["cache_sha256"] == cfg["sources"]["dense"]["sha256"],
              "B4 trained on a different dense input")

    unique_train = np.union1d(pools["H"]["rows"], pools["W"]["rows"])
    all_a = amplitude(grid, unique_train)
    a_train = {d: all_a[np.searchsorted(unique_train, pool["rows"])]
               for d, pool in pools.items()}
    spectra_a = {d: spectrum(x, pre) for d, x in a_train.items()}
    spectra_z, train_z, provenance = {}, {}, []
    seed_order = pop["seeds"]
    ordered = sorted(zip(labels, cells, strict=True),
                     key=lambda pair: pair[1][0] != pop["preflight_seed"])
    for name, (_, direction, _) in ordered:
        pool = pools[direction]
        item = source["models"][name]
        exact(item["train"], pool["rows"], f"{name}: training row manifest")
        exact(item["labels"], pool["labels"], f"{name}: training label manifest")
        check(item["train_sha256"] == row_digest(pool["rows"]), f"{name}: train row digest")
        arrays, receipt = stage_arrays(root / "models" / name, name, source, source_hash, item,
                                       "train", {"": pool["rows"]}, provenance)
        check(receipt["train_sha256"] == item["train_sha256"] and receipt["z_linear_max_delta"] == 0,
              f"{name}: train Z receipt")
        train_z[name] = arrays["Z"]
        spectra_z[name] = spectrum(arrays["Z"], pre)
        check(spectra_z[name][4][0] <= pre["common_k_upper_bound"],
              f"{name}: sigma25 exceeds tau; check EMA/cache/numerics")

    widths = {d: [min(pre["common_k_upper_bound"], spectra_a[d][4][i],
                      *(spectra_z[label][4][i] for label, cell in zip(labels, cells, strict=True)
                        if cell[1] == d)) for i in range(2)] for d in DIRECTIONS}
    check(all(k[0] > 0 for k in widths.values()), f"Zero primary common rank: {widths}")
    spectra = {
        "k": {d: widths[d][0] for d in DIRECTIONS},
        "k_2tau": {d: widths[d][1] for d in DIRECTIONS},
        "A56": {d: describe_spectrum(spectra_a[d], widths[d]) for d in DIRECTIONS},
        "Z256": {label: describe_spectrum(spectra_z[label], widths[cell[1]])
                 for label, cell in zip(labels, cells, strict=True)},
    }
    a_cal, a_dev = amplitude(grid, cal), amplitude(grid, layout.ravel()).reshape(3, 993, 56)
    a_scores, fits = {}, []
    for d in DIRECTIONS:
        a_scores[d], stats = refit(a_train[d], a_cal, a_dev, spectra_a[d], widths[d],
                                   pools[d], penalty, alternatives)
        fits.extend(stats)

    primary, sensitivity = {}, {}
    schedules = {}
    for name, (seed, direction, arm) in ordered:
        folder = root / "models" / name
        item = source["models"][name]
        held, receipt = stage_arrays(folder, name, source, source_hash, item, "heldout",
                                     {"_cal": cal, "_dev": dev}, provenance)
        train_receipt = read_json(folder / "train.json")
        check(receipt["model_state_sha256"] == train_receipt["model_state_sha256"],
              f"{name}: train/heldout model state")
        for suffix in ("cal", "dev"):
            proof = receipt[suffix]
            check(proof["z_linear_max_delta"] == proof["hook_max_delta"] == proof["threshold_flips"] == 0
                  and 0 <= proof["b4_max_delta"] <= 1e-5, f"{name}: B6 O and Z replay receipt")
        check(cutoff(held["O_cal"], rank) == item["cutoffs"][0], f"{name}: B6 O cutoff")
        if b4:
            ledger = load_b4(b4, name, seed, direction, arm, item, cal, dev, held, rank)
            slot = (seed, direction)
            check(schedules.setdefault(slot, ledger) == ledger, f"{name}: matched-arm schedule")

        z_scores, stats = refit(train_z[name], held["Z_cal"], held["Z_dev"][position],
                                spectra_z[name], widths[direction], pools[direction], penalty,
                                alternatives)
        fits.extend(stats)
        i = seed_order.index(seed)

        def store(dict_, key, scores):
            if key not in dict_:
                dict_[key] = (np.empty((len(seed_order), len(cal))),
                              np.empty((len(seed_order), *layout.shape)))
            dict_[key][0][i], dict_[key][1][i] = scores

        store(primary, (arm, direction, "O"), (held["O_cal"], held["O_dev"][position]))
        for symbol, values in (("A", a_scores[direction]), ("Z", z_scores)):
            for (mode, objective), scores in values.items():
                if mode:
                    store(sensitivity, (arm, direction, symbol, mode), scores)
                else:
                    store(primary, (arm, direction, f"{symbol}k_{objective}"), scores)
    joins = {
        "calibration_rows": len(cal), "dev_ancestors": [989, 993], "ordered_dev_rows_sha256": row_digest(layout),
        "calibration_rows_sha256": row_digest(cal),
        "train_rows_sha256": {d: row_digest(pool["rows"]) for d, pool in pools.items()},
        "b5_dev_sample_ancestor_manifest_sha256": b5_hash,
        "verified_b6_npz": len(provenance),
        "b6_npz_hash_list_sha256": hashlib.sha256("".join(provenance).encode("ascii")).hexdigest(),
        "b4_scores_and_schedule_replayed": len(cells) if b4 else 0,
    }
    fits = {
        "method": "accelerated_gradient_float64", "count_including_sensitivities": len(fits),
        "A_primary_fits": 4, "Z_primary_fits": 2 * len(cells),
        "max_iterations": max(item[0] for item in fits), "max_gradient_inf": max(item[1] for item in fits),
        "max_l2_distance_to_optimum_bound": max(item[2] for item in fits),
    }
    return primary, sensitivity, spectra, fits, joins


def compare_predictions(path, primary, rank):
    comparisons = {}
    with np.load(path, allow_pickle=False) as supplied:
        check(len(set(supplied.files)) == len(supplied.files), "Duplicate prediction keys")
        for (arm, direction, method), (cal, dev) in primary.items():
            name = f"{arm}__{direction}__{method}"
            cal_other, dev_other = (supplied[f"{name}__{suffix}"] for suffix in ("cal", "dev"))
            delta = []
            close = True
            for independently_fit, reported in ((cal, cal_other), (dev, dev_other)):
                check(reported.shape == independently_fit.shape and reported.dtype.kind == "f"
                      and np.isfinite(reported).all(), f"{name}: prediction shape/type/finiteness")
                error = float(np.max(np.abs(independently_fit - reported)))
                delta.append(error)
                close &= (error == 0 if method == "O" else
                          bool(np.allclose(independently_fit, reported, rtol=2e-7, atol=2e-6)))
            cut, cut_other = cutoff(cal, rank), cutoff(cal_other, rank)
            hit = dev > cut[:, None, None]
            hit_other = dev_other > cut_other[:, None, None]
            flips = int(np.count_nonzero(hit != hit_other))
            comparisons[name] = {"max_abs_cal": delta[0], "max_abs_dev": delta[1],
                                 "max_abs_cut": float(np.max(np.abs(cut - cut_other))),
                                 "dev_decision_disagreements": flips, "pass": close and flips == 0}
    return comparisons


def analyze(primary, sensitivity, cfg):
    evaluation, stops = cfg["evaluation"], cfg["stops"]
    rank = evaluation["threshold"]["rank_descending"]
    target = evaluation["threshold"]["target_fpr"]
    nseeds = len(cfg["population"]["seeds"])
    counts, seeds, cal_counts = redraws(evaluation, nseeds)
    counts_float = counts.astype(np.float64)
    confidence = evaluation["bootstrap"]["confidence"]
    labels = ("fpr", "seen_recall", "unseen_recall", "equal_fpr_unseen_recall", "unseen_auroc")
    seen = {"H": 1, "W": 2}
    values, draws, nested, hits, points = {}, {}, {}, {}, {}

    def role_point(cell, n):
        arm, direction, method = cell
        cal, dev = primary[cell]
        return point_values(cal, dev[:, :, :n], seen[direction], rank, target)

    for cell in primary:
        arm, direction, method = cell
        name = f"{arm}__{direction}__{method}"
        metric, hit, cuts = role_point(cell, 989)
        values[cell] = metric.mean(axis=0)
        hits[cell] = hit
        draws[cell] = fixed_draws(hit[:, 3 - seen[direction]], counts_float, seeds)
        nested[cell] = role_point(cell, 993)[0].mean(axis=0)
        cal = primary[cell][0]
        points[name] = dict(zip(labels, values[cell].tolist(), strict=True))
        points[name].update(nested_993_unseen_recall=float(nested[cell][2]),
                            cutoffs=cuts.tolist(), cal_ties=(cal == cuts[:, None]).sum(axis=1).tolist(),
                            cal_above=(cal > cuts[:, None]).sum(axis=1).tolist())

    def contrast(terms):
        by_dir, boot = {}, []
        for d in DIRECTIONS:
            average = sum(weight * values[arm, d, head] for weight, arm, head in terms)
            sampled = sum(weight * draws[arm, d, head] for weight, arm, head in terms)
            n993 = sum(weight * nested[arm, d, head][2] for weight, arm, head in terms)
            by_dir[d] = dict(zip(labels, average.tolist(), strict=True))
            by_dir[d].update(nested_993_unseen_recall=float(n993),
                             fixed_unseen_ci=interval(sampled, confidence))
            boot.append(sampled)
        macro = {key: (by_dir["H"][key] + by_dir["W"][key]) / 2
                 for key in (*labels, "nested_993_unseen_recall")}
        macro["fixed_unseen_ci"] = interval((boot[0] + boot[1]) / 2, confidence)
        return {"direction": by_dir, "macro": macro}

    contrasts = {}
    for arm in ARMS:
        definitions = {
            "candidate_vs_original": ((1, "Ak_pair_true"), (-1, "O")),
            "representation_point": ((1, "Ak_point"), (-1, "Zk_point")),
            "representation_pair": ((1, "Ak_pair_true"), (-1, "Zk_pair_true")),
            "objective_Ak": ((1, "Ak_pair_true"), (-1, "Ak_point")),
            "objective_Zk": ((1, "Zk_pair_true"), (-1, "Zk_point")),
            "interaction": ((1, "Ak_pair_true"), (-1, "Ak_point"),
                            (-1, "Zk_pair_true"), (1, "Zk_point")),
        }
        contrasts[arm] = {name: contrast([(w, arm, method) for w, method in terms])
                          for name, terms in definitions.items()}
        exchange = {}
        for d in DIRECTIONS:
            old, new = (hits[arm, d, method] for method in ("O", "Ak_pair_true"))
            exchange[d] = {
                "added_false_positives": int(np.count_nonzero(new[:, 0] & ~old[:, 0])),
                "removed_false_positives": int(np.count_nonzero(old[:, 0] & ~new[:, 0])),
                "added_unseen_misses": int(np.count_nonzero(old[:, 3 - seen[d]] & ~new[:, 3 - seen[d]])),
                "recovered_unseen_misses": int(np.count_nonzero(new[:, 3 - seen[d]] & ~old[:, 3 - seen[d]])),
            }
        contrasts[arm]["candidate_vs_original"]["exchange"] = exchange
    point_terms = [(1, "i1d1", "Zk_point"), (-1, "i1d0", "Zk_point")]
    pair_terms = [(1, "i1d1", "Zk_pair_true"), (-1, "i1d0", "Zk_pair_true")]
    contrasts["matched_arms"] = {
        "Zk_point": contrast(point_terms),
        "Zk_pair_true": contrast(pair_terms),
        "Zk_pairing_interaction": contrast(pair_terms + [(-w, arm, head) for w, arm, head in point_terms]),
    }

    def bootstrap_calibration(arm, direction, method):
        cal, dev = primary[arm, direction, method]
        return redrawn_threshold_rates(cal, dev[:, 3 - seen[direction], :989], counts,
                                      seeds, cal_counts, rank)

    deployment_cfg = stops["candidate_vs_original_required"]
    arm = deployment_cfg["arm"]
    calibration_by_direction = {d: bootstrap_calibration(arm, d, "Ak_pair_true")
                                - bootstrap_calibration(arm, d, "O") for d in DIRECTIONS}
    calibration_delta = np.mean(list(calibration_by_direction.values()), axis=0)
    deployment = contrasts[arm]["candidate_vs_original"]
    deployment["resampled_calibration"] = {"draw_mean": float(calibration_delta.mean()),
                                           "ci": interval(calibration_delta, confidence),
                                           "direction": {d: {"draw_mean": float(draw.mean()),
                                                              "ci": interval(draw, confidence)}
                                                         for d, draw in calibration_by_direction.items()}}
    macro = deployment["macro"]
    direction = deployment["direction"]
    deploy_gates = {
        "macro_gain": macro["unseen_recall"] >= deployment_cfg["macro_unseen_gain_min_pp"] / 100,
        "positive_fixed_ci": macro["fixed_unseen_ci"][0] > 0,
        "positive_both_directions": all(direction[d]["unseen_recall"] > 0 for d in DIRECTIONS),
        "fpr_increase_within_limit": all(direction[d]["fpr"] <=
                                        deployment_cfg["fpr_increase_each_direction_max_pp"] / 100
                                        for d in DIRECTIONS),
        "seen_recall_within_limit": all(direction[d]["seen_recall"] >=
                                        -deployment_cfg["seen_recall_loss_each_direction_max_pp"] / 100
                                        for d in DIRECTIONS),
        "positive_equal_fpr": macro["equal_fpr_unseen_recall"] > 0,
        "positive_resampled_calibration": float(calibration_delta.mean()) > 0,
        "positive_nested_993": macro["nested_993_unseen_recall"] > 0,
    }

    representation, pairing, interaction = {}, {}, {}
    for arm in ARMS:
        gains = {}
        for mode in ("native", "rank2", "low", "high"):
            signed = []
            for d in DIRECTIONS:
                for symbol, sign in (("A", 1), ("Z", -1)):
                    result = sensitivity.get((arm, d, symbol, mode))
                    if result is not None:
                        cal, dev = result
                        rate = (dev[:, 3 - seen[d], :989] > cutoff(cal, rank)[:, None]).mean()
                        signed.append(sign * rate)
            gains[mode] = float(sum(signed) / 2) if len(signed) == 4 else None
        rep = contrasts[arm]["representation_pair"]
        gates = {
            "positive_fixed_ci": rep["macro"]["fixed_unseen_ci"][0] > 0,
            "positive_both_directions": all(rep["direction"][d]["unseen_recall"] > 0 for d in DIRECTIONS),
            "fpr_increase_within_limit": all(rep["direction"][d]["fpr"] <=
                                            stops["representation_pair_required"]
                                            ["fpr_increase_each_direction_max_pp"] / 100
                                            for d in DIRECTIONS),
            "positive_equal_fpr": rep["macro"]["equal_fpr_unseen_recall"] > 0,
            **{f"positive_{key}": value is not None and value > 0 for key, value in gains.items()},
        }
        representation[arm] = {"sensitivity_macro": gains, "gates": gates, "pass": all(gates.values())}
        obj = contrasts[arm]["objective_Ak"]
        objective_support = (obj["macro"]["fixed_unseen_ci"][0] > 0
                             and all(obj["direction"][d]["unseen_recall"] > 0 for d in DIRECTIONS)
                             and obj["macro"]["equal_fpr_unseen_recall"] > 0)
        missing_encoding_history = cfg.get("policy", {}).get("no_verified_encoding_history", False)
        pairing[arm] = {
            "objective_support": objective_support,
            "conditioned_coverage": dict.fromkeys(DIRECTIONS, 0.0 if missing_encoding_history else None),
            "reason": ("encoding_history_unverified" if missing_encoding_history
                       else "conditioned_pairings_not_replayed"),
            "pass": False,
        }
        delta = contrasts[arm]["interaction"]
        interaction[arm] = (delta["macro"]["fixed_unseen_ci"][0] > 0
                            and all(delta["direction"][d]["unseen_recall"] > 0 for d in DIRECTIONS))

    return {
        "units": "fraction", "points_989": points, "contrasts": contrasts,
        "bootstrap_counts_sha256": {name: row_digest(array) for name, array in
                                    zip(("dev", "seed", "cal"), (counts, seeds, cal_counts), strict=True)},
        "stops": {"deployment_pass": all(deploy_gates.values()), "deployment_gates": deploy_gates,
                  "representation_pair": representation, "ancestor_pairing": pairing,
                  "interaction_signal": interaction, "scientific_advancement": False},
    }


def verify(config_path, output):
    config_bytes = config_path.read_bytes()
    cfg = json.loads(config_bytes)
    pop = cfg["population"]
    check(tuple(pop["arms"]) == ARMS and tuple(d["train"] for d in pop["directions"]) == DIRECTIONS
          and tuple(pop["role_order"]) == ROLES and len(pop["seeds"]) == len(set(pop["seeds"])) == 14
          and pop["regime"] == "D" and pop["view"] == "original"
          and pop["primary_dev_layout"] == "989" and pop["nested_sensitivity_layout"] == "993",
          "Unsupported HEAD_B population")
    check(tuple(cfg["design"]["primary_cells_per_arm"]) == METHODS[1:], "Unsupported primary methods")
    cells = list(product(pop["seeds"], DIRECTIONS, ARMS))
    b6 = cfg["sources"]["b6"]
    root = Path(b6["root"])
    inputs_path = root / b6["inputs_file"]
    source_hash = seal(inputs_path, b6["inputs_sha256"])
    source = read_json(inputs_path)
    analysis_path = root / "analysis.json"
    analysis_hash = seal(analysis_path, b6["analysis_sha256"])
    check(read_json(analysis_path)["input_sha256"] == source_hash, "B6 analysis input reference")
    dense = cfg["sources"]["dense"]
    dense_path = Path(dense["path"])
    dense_hash = seal(dense_path, dense["sha256"])
    import torch

    torch.set_num_threads(1)
    cached = torch.load(dense_path, map_location="cpu", weights_only=True, mmap=True)
    grid = cached["residual"].numpy()
    rows = cached["rows"]
    check(list(grid.shape) == dense["residual_shape"] and grid.dtype == np.float32
          and len(rows) == len(grid), "Dense cache layout/dtype")
    check(cached["source"]["exact_grid"], "Dense cache is missing exact-grid provenance")

    primary, sensitivity, spectra, fits, joins = load_and_refit(
        cfg, root, source, source_hash, grid, rows, cells)
    predictions = output / "predictions.npz"
    prediction_digest = digest(predictions)
    comparisons = compare_predictions(predictions, primary, cfg["evaluation"]["threshold"]["rank_descending"])
    check(digest(predictions) == prediction_digest, "Predictions changed during verification")
    ok = all(item["pass"] for item in comparisons.values())
    result = analyze(primary, sensitivity, cfg)
    return {
        "status": "pass" if ok else "prediction_mismatch",
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "verifier_sha256": digest(Path(__file__)),
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
        "sources_sha256": {"dense": dense_hash, "b6_inputs": source_hash, "b6_analysis": analysis_hash,
                           "predictions": prediction_digest},
        "input_checks": joins, "spectra": spectra, "fits": fits,
        "predictions": {"checked": len(comparisons),
                        "max_abs_cal": max(x["max_abs_cal"] for x in comparisons.values()),
                        "max_abs_dev": max(x["max_abs_dev"] for x in comparisons.values()),
                        "max_abs_cut": max(x["max_abs_cut"] for x in comparisons.values()),
                        "decision_disagreements": sum(x["dev_decision_disagreements"]
                                                     for x in comparisons.values()),
                        "failures": {key: value for key, value in comparisons.items() if not value["pass"]}},
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.config, args.output)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    except (OSError, EOFError, BadZipFile, ValueError, LookupError, TypeError,
            ImportError, RuntimeError, np.linalg.LinAlgError) as error:
        print(json.dumps({"status": "error", "type": type(error).__name__, "message": str(error)},
                         ensure_ascii=True))
        return 1
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
