"""CPU training-only readouts for the HEAD_B cached transfer comparison.

Keep row joins, artifact seals, folds, calibration, and evaluation in the caller.
Set BLAS thread limits before importing NumPy (HEAD_B uses one thread).
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from event_lag import paired_fit


_STRATA_FIELDS = ("source", "native_width", "native_height", "native_fps", "encoding_history")
_UNKNOWN = {"", "unknown", "missing", "unverified", "none", "null", "nan", "n/a", "na", "unspecified", "-", "?"}


@dataclass(frozen=True)
class LinearHead:
    """Single-video head in the original input coordinates."""

    center: np.ndarray
    weights: np.ndarray
    n_weights: int
    loss: float
    gradient_inf: float
    iterations: int


@dataclass(frozen=True)
class _Spectrum:
    center: np.ndarray
    centered: np.ndarray
    singular: np.ndarray
    basis: np.ndarray
    tau: float

    def rank(self, multiplier=1.0):
        return int(np.count_nonzero(self.singular > multiplier * self.tau))

    def diagnostics(self, k, multiplier):
        relative = self.singular / self.singular[0]
        return {
            "singular_values": self.singular.tolist(),
            "tau": self.tau,
            "rank": self.rank(),
            "sensitivity_tau": multiplier * self.tau,
            "sensitivity_rank": self.rank(multiplier),
            "variance_retained": float(np.sum(relative[:k] ** 2) / np.sum(relative ** 2)),
        }


def _matrix(values, name, width=None):
    matrix = np.asarray(values)
    if (
        matrix.ndim != 2 or matrix.shape[1] == 0
        or (width is not None and matrix.shape[1] != width)
        or matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all()
    ):
        raise ValueError(f"{name} must be a finite real row matrix with width {width}")
    return matrix.astype(np.float64, copy=False)


def score_head(head, X):
    """Return one FP64 score per raw A56 or Z256 row using a fitted LinearHead."""
    matrix = _matrix(X, "score input", len(head.weights))
    result = (matrix - head.center) @ head.weights
    if not np.isfinite(result).all():
        raise ValueError("nonfinite transfer head scores")
    return result


def _validate_pairs(pairs, row_count):
    pairs = np.asarray(pairs)
    if (
        pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2
        or pairs.dtype.kind not in "iu" or pairs.size != row_count
        or not np.array_equal(np.sort(pairs, axis=None), np.arange(row_count))
    ):
        raise ValueError("pairs must cover every local training row once in [real, fake] order")
    return pairs.astype(np.intp, copy=False)


def _spectrum(matrix, epsilon, cfg):
    center = matrix.mean(axis=0)
    centered = matrix - center
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    n, p = matrix.shape
    tau = max(
        cfg["absolute_rms_floor"] * np.sqrt(n),
        cfg["relative_floor"] * singular[0],
        cfg["roundoff_multiplier"] * epsilon * np.sqrt(n * p) * np.max(np.abs(matrix)),
    )
    return _Spectrum(center, centered, singular, basis, float(tau))


def _logistic(design, coefficient, cfg):
    """Each row is the signed design for one positive margin."""
    n, p = design.shape
    weights = np.zeros(p)
    penalty = 2 * coefficient
    identity = np.eye(p)
    for step in range(cfg["max_iterations"] + 1):
        margin = design @ weights
        losses = np.logaddexp(0, -margin)
        loss = float(losses.mean() + coefficient * (weights @ weights))
        correct = np.exp(-losses)
        wrong = np.exp(-np.logaddexp(0, margin))
        gradient = -(design.T @ wrong) / n + penalty * weights
        error = float(np.max(np.abs(gradient)))
        if error <= cfg["gradient_inf_tolerance"]:
            return weights, loss, error, step
        if step == cfg["max_iterations"]:
            break
        curvature = design.T @ (design * (wrong * correct)[:, None]) / n + penalty * identity
        direction = np.linalg.solve(curvature, gradient)
        descent = gradient @ direction
        for attempt in range(30):
            fraction = 0.5 ** attempt
            candidate = weights - fraction * direction
            candidate_loss = np.logaddexp(0, -(design @ candidate)).mean() + coefficient * (candidate @ candidate)
            # Near the optimum the Newton decrement can be below FP64 loss resolution.
            slack = 8 * np.finfo(np.float64).eps * max(1.0, loss)
            if candidate_loss <= loss - 1e-4 * fraction * descent + slack:
                weights = candidate
                break
        else:
            raise ValueError(f"transfer head line search failed at step {step}, gradient={error:.3g}")
    raise ValueError(f"transfer head Newton did not converge, gradient={error:.3g}")


def _ridge(design, alpha):
    n, p = design.shape
    gram = design.T @ design / n + alpha * np.eye(p)
    weights = np.linalg.solve(gram, design.mean(axis=0))
    residual = design @ weights - 1
    loss = (residual @ residual / n + alpha * (weights @ weights)) / 2
    gradient = design.T @ residual / n + alpha * weights
    return weights, float(loss), float(np.max(np.abs(gradient))), 1


def _coordinates(spectrum, k):
    scale = spectrum.singular[0] / np.sqrt(len(spectrum.centered))
    if k is None:
        return spectrum.centered / scale, None, scale
    basis = spectrum.basis[:k]
    return (spectrum.centered @ basis.T) / scale, basis, scale


def _fit_family(spectrum, pairs, k, prefix, coefficient, cfg, objectives, ridge_alpha=None):
    coords, basis, scale = _coordinates(spectrum, k)
    real, fake = coords[pairs[:, 0]], coords[pairs[:, 1]]
    heads = {}
    for name in objectives:
        design = np.concatenate((-real, fake)) if name == "point" else fake - real
        fitted = _ridge(design, ridge_alpha) if ridge_alpha is not None else _logistic(design, coefficient, cfg)
        weights, loss, error, steps = fitted
        raw_weights = weights if basis is None else weights @ basis
        heads[f"{prefix}_{name}"] = LinearHead(spectrum.center, raw_weights / scale, len(weights), loss, error, steps)
    return heads


def _text(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return None if value.casefold() in _UNKNOWN else value


def _positive_fraction(value, *, integer=False):
    if isinstance(value, (bool, np.bool_)) or value is None:
        return None
    try:
        number = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        return None
    if number <= 0 or (integer and number.denominator != 1):
        return None
    return str(number)


def _native_key(record):
    if record is None:
        return None
    if not isinstance(record, Mapping):
        raise ValueError("each side of strata must be a mapping or None")
    key = (
        _text(record.get("source")),
        _positive_fraction(record.get("native_width"), integer=True),
        _positive_fraction(record.get("native_height"), integer=True),
        _positive_fraction(record.get("native_fps")),
        _text(record.get("encoding_history")),
    )
    return None if None in key else key


def _derange(pairs, groups, seeds):
    maps = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        result = pairs.copy()
        for group in groups:
            order = rng.permutation(group)
            shift = int(rng.integers(1, len(order)))
            result[order, 1] = pairs[np.roll(order, shift), 1]
        maps[seed] = result
    return maps


def _pseudo_pairs(pairs, strata, ancestor_ids, cfg):
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("pseudo-pair seeds must be nonempty and unique")
    if strata is not None and len(strata) != len(pairs):
        raise ValueError("strata must have one (real, original fake) record per pair")
    if ancestor_ids is None:
        order = list(range(len(pairs)))  # Caller guarantees canonical ancestor order.
    else:
        if (
            len(ancestor_ids) != len(pairs) or any(not isinstance(x, str) or not x for x in ancestor_ids)
            or len(set(ancestor_ids)) != len(pairs)
        ):
            raise ValueError("ancestor_ids must be distinct nonempty strings aligned to pairs")
        order = sorted(range(len(pairs)), key=ancestor_ids.__getitem__)

    groups = defaultdict(list)
    missing = []
    for index in order:
        entry = None if strata is None else strata[index]
        if entry is None:
            missing.append(index)
            continue
        real, fake = entry
        real_key, fake_key = _native_key(real), _native_key(fake)
        if real_key is None or fake_key is None:
            missing.append(index)
        else:
            groups[real_key + fake_key].append(index)
    ordered_groups = [groups[key] for key in sorted(groups)]
    eligible = [group for group in ordered_groups if len(group) > 1]
    singletons = [group[0] for group in ordered_groups if len(group) == 1]
    conditioned = _derange(pairs, eligible, seeds)
    moved = {seed: int(np.count_nonzero(mapping[:, 1] != pairs[:, 1])) for seed, mapping in conditioned.items()}
    fraction = min(moved.values()) / len(pairs)
    qualified = fraction >= cfg["minimum_deranged_fraction_each_direction"]
    return {
        "qualified": qualified,
        "status": "coverage_passed" if qualified else "conditioned_effect_unresolved",
        "deranged_fraction": fraction,
        "deranged_counts": moved,
        "missing_positions": missing,
        "singleton_positions": singletons,
        "conditioned_maps": conditioned,
        "global_maps": {} if qualified else _derange(pairs, [order], seeds),
    }


def fit_direction(A, Z, pairs, strata, cfg, *, ancestor_ids=None):
    """Fit one direction (or one caller-constructed training fold) from aligned training rows.

    A is [N,56]. Z maps (seed, arm) to [N,256], with both arms and the seeds
    in cfg['population']. All matrices use the same local row order. If Z has
    already been cast to FP64, rank tolerance still uses its configured FP32
    storage precision. pairs is integer [N/2,2] with columns real/fake, with
    rows sorted by ancestor ID unless ancestor_ids is supplied. strata is None
    or a sequence aligned to pairs, each entry None or (real_fields, fake_fields).
    The caller supplies verified native fields only, using keys in
    cfg['design']['pseudo_pair']['within_joint_real_original_fake_strata'].
    source and encoding_history are canonical strings; FPS may be a rational.

    Results use families result['primary'|'native'|'rank_sensitivity']['A'|'Z'].
    'A' contains shared named LinearHeads; 'Z' maps (seed, arm) to named heads.
    penalty_sensitivity is keyed by penalty coefficient and has the same layout.
    pseudo_pair includes coverage, maps, and per-seed families under
    conditioned_heads and global_heads. A zero rank in the 2*tau sensitivity
    returns rank_sensitivity=None; a zero primary rank raises ValueError.
    The caller owns fold assignment and must exclude held-out ancestors before
    calling this function. Do not pass evaluation data into rank or fit.
    """
    design_cfg, population = cfg["design"], cfg["population"]
    pre, head_cfg = design_cfg["preprocessing"], design_cfg["head"]
    pseudo_cfg = design_cfg["pseudo_pair"]
    if tuple(pseudo_cfg["within_joint_real_original_fake_strata"]) != _STRATA_FIELDS:
        raise ValueError("unexpected native strata contract")
    seeds, arms = population["seeds"], population["arms"]
    endpoints = [(seed, arm) for seed in seeds for arm in arms]
    if (
        set(arms) != {"i1d1", "i1d0"} or not seeds or len(endpoints) != len(set(endpoints))
        or set(Z) != set(endpoints)
    ):
        raise ValueError("Z must contain every configured (seed, arm) for both matched arms")
    a_cfg, z_cfg = (design_cfg["representations"][name] for name in ("A56", "Z256"))
    a_matrix = _matrix(A, "A56", a_cfg["width"])
    pairs = _validate_pairs(pairs, len(a_matrix))
    a = _spectrum(a_matrix, np.finfo(a_cfg["storage_dtype"]).eps, pre)
    z = {}
    rank_bound = min(24, pre["common_k_upper_bound"])
    for endpoint in endpoints:
        matrix = _matrix(Z[endpoint], f"Z256 {endpoint}", z_cfg["width"])
        if len(matrix) != len(a_matrix):
            raise ValueError(f"Z256 {endpoint} row count differs from A56")
        spectrum = _spectrum(matrix, np.finfo(z_cfg["storage_dtype"]).eps, pre)
        if spectrum.rank() > 24:
            raise ValueError(f"Z256 {endpoint}: sigma_25 exceeds tau; verify EMA readout, cache identity and numerics")
        z[endpoint] = spectrum
    k = min(rank_bound, a.rank(), *(spectrum.rank() for spectrum in z.values()))
    if k <= 0:
        raise ValueError("zero common effective training rank for direction")
    multiplier = pre["rank_threshold_sensitivity_multiplier"]
    k_sensitivity = min(rank_bound, a.rank(multiplier), *(s.rank(multiplier) for s in z.values()))
    coefficient = head_cfg["penalty_coefficient"]
    pseudo = _pseudo_pairs(pairs, strata, ancestor_ids, pseudo_cfg)

    def family(mapping, k_fit, penalty, objectives=("point", "pair_true")):
        a_prefix, z_prefix = ("A56", "Z256") if k_fit is None else ("Ak", "Zk")
        return {
            "A": _fit_family(a, mapping, k_fit, a_prefix, penalty, head_cfg, objectives),
            "Z": {
                endpoint: _fit_family(spectrum, mapping, k_fit, z_prefix, penalty, head_cfg, objectives)
                for endpoint, spectrum in z.items()
            },
        }

    primary = family(pairs, k, coefficient)
    for label in ("conditioned", "global"):
        pseudo[f"{label}_heads"] = {
            seed: (
                family(mapping, k, coefficient, ("pair_pseudo",))
                if not np.array_equal(mapping, pairs)
                else {
                    "A": {"Ak_pair_pseudo": primary["A"]["Ak_pair_true"]},
                    "Z": {endpoint: {"Zk_pair_pseudo": heads["Zk_pair_true"]} for endpoint, heads in primary["Z"].items()},
                }
            )
            for seed, mapping in pseudo[f"{label}_maps"].items()
        }

    bridges = design_cfg["historical_bridges"]
    legacy_alpha = bridges["A56_event_lag_pair_ridge"]["ridge_alpha"]
    real, fake = a_matrix[pairs[:, 0]], a_matrix[pairs[:, 1]]
    legacy_weights = paired_fit(real, fake, legacy_alpha)
    legacy_scale = np.maximum(np.concatenate((real, fake)).std(axis=0), 1e-8)
    legacy_delta = (fake - real) / legacy_scale
    legacy_coefficients = legacy_weights * legacy_scale
    residual = legacy_delta @ legacy_coefficients - 1
    legacy_gradient = legacy_delta.T @ residual / len(pairs) + legacy_alpha * legacy_coefficients
    legacy_loss = (np.mean(residual ** 2) + legacy_alpha * (legacy_coefficients @ legacy_coefficients)) / 2
    matched_alpha = bridges["A56_matched_penalty_pair_ridge"]["ridge_alpha"]
    matched = _fit_family(a, pairs, None, "A56", coefficient, head_cfg, ("pair_true",), matched_alpha)
    return {
        "k": k,
        "k_sensitivity": k_sensitivity,
        "rank": {
            "A56": a.diagnostics(k, multiplier),
            "Z256": {endpoint: spectrum.diagnostics(k, multiplier) for endpoint, spectrum in z.items()},
        },
        "primary": primary,
        "native": family(pairs, None, coefficient),
        "rank_sensitivity": (
            None if not k_sensitivity else primary if k_sensitivity == k else family(pairs, k_sensitivity, coefficient)
        ),
        "penalty_sensitivity": {
            value: family(pairs, k, value) for value in head_cfg["penalty_sensitivity_coefficients"]
        },
        "pseudo_pair": pseudo,
        "historical": {
            "A56_event_lag_pair_ridge": LinearHead(
                np.zeros(a_matrix.shape[1]), legacy_weights, a_matrix.shape[1],
                float(legacy_loss), float(np.max(np.abs(legacy_gradient))), 1,
            ),
            "A56_matched_penalty_pair_ridge": matched["A56_pair_true"],
        },
    }
