"""One-coefficient CPU fit for fixed-original-logit A-R4 readout correction."""

import numpy as np


L2 = 0.005
GRADIENT_TOLERANCE = 1e-9
CONSTANT_SCALE_FLOOR = 1e-12
SATURATION_LOGIT = 4.59511985013459  # logit(0.99)


def sigmoid(values):
    x = np.asarray(values, dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    ex = np.exp(x[~positive])
    out[~positive] = ex / (1.0 + ex)
    return out


def _objective_gradient(beta, o, z, y):
    corrected = o + beta * z
    loss = np.logaddexp(0.0, corrected) - y * corrected
    objective = float(loss.mean() + L2 * beta * beta)
    gradient = float(np.mean(z * (sigmoid(corrected) - y)) + 2.0 * L2 * beta)
    return objective, gradient


def fit_beta(original_logits, scalar, labels):
    """Fit standardized scalar with O coefficient fixed to one and no intercept."""
    o = np.asarray(original_logits, dtype=np.float64)
    raw = np.asarray(scalar, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if o.ndim != 1 or raw.shape != o.shape or y.shape != o.shape or not len(o):
        raise ValueError("Expected equally sized nonempty one-dimensional arrays")
    if not np.isfinite(o).all() or not np.isfinite(raw).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite training input")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("Labels must be binary")

    mean = float(raw.mean())
    std = float(raw.std(ddof=0))
    raw_variance = float(raw.var(ddof=0))
    saturation = {
        "fraction_abs_logit_above_4_595": float(np.mean(np.abs(o) > SATURATION_LOGIT)),
        "max_abs_logit": float(np.max(np.abs(o))),
        "mean_bce": float(np.mean(np.logaddexp(0.0, o) - y * o)),
        "fraction_correct_class_probability_above_0_99": float(
            np.mean(np.where(y == 1, sigmoid(o) > 0.99, sigmoid(o) < 0.01))
        ),
    }
    if std <= CONSTANT_SCALE_FLOOR:
        return {
            "mean": mean,
            "std": std,
            "raw_variance": raw_variance,
            "beta_zero_data_gradient": 0.0,
            "beta_zero_data_gradient_status": "fixed_zero_scale_degenerate",
            "beta": 0.0,
            "gradient_at_solution": 0.0,
            "objective_at_solution": float(np.mean(np.logaddexp(0.0, o) - y * o)),
            "degenerate_scale": True,
            "saturation": saturation,
            "contribution_quantiles": [0.0] * 5,
        }

    z = (raw - mean) / std
    data_gradient_zero = float(np.mean(z * (sigmoid(o) - y)))

    lo, hi = -1.0, 1.0
    _, grad_lo = _objective_gradient(lo, o, z, y)
    _, grad_hi = _objective_gradient(hi, o, z, y)
    for _ in range(80):
        if grad_lo <= 0 <= grad_hi:
            break
        if grad_lo > 0:
            hi, grad_hi = lo, grad_lo
            lo *= 2.0
            _, grad_lo = _objective_gradient(lo, o, z, y)
        else:
            lo, grad_lo = hi, grad_hi
            hi *= 2.0
            _, grad_hi = _objective_gradient(hi, o, z, y)
    else:
        raise ArithmeticError("Could not bracket the convex one-coefficient optimum")

    beta = 0.0
    objective = float("nan")
    gradient = float("inf")
    for _ in range(256):
        beta = (lo + hi) / 2.0
        objective, gradient = _objective_gradient(beta, o, z, y)
        if abs(gradient) <= GRADIENT_TOLERANCE:
            break
        if gradient < 0:
            lo = beta
        else:
            hi = beta
    if not np.isfinite((beta, objective, gradient)).all() or abs(gradient) > GRADIENT_TOLERANCE:
        raise ArithmeticError(f"Fit did not converge: beta={beta}, gradient={gradient}")

    contribution = beta * z
    return {
        "mean": mean,
        "std": std,
        "raw_variance": raw_variance,
        "beta_zero_data_gradient": data_gradient_zero,
        "beta_zero_data_gradient_status": "computed_on_standardized_training_scalar",
        "beta": float(beta),
        "gradient_at_solution": float(gradient),
        "objective_at_solution": float(objective),
        "degenerate_scale": False,
        "saturation": saturation,
        "contribution_quantiles": np.quantile(
            contribution, (0.0, 0.25, 0.5, 0.75, 1.0)
        ).tolist(),
    }
