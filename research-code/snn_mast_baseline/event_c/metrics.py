"""Deterministic low-FPR metrics and paired views for the exposed development set."""
import math

import numpy as np

from contract import require


def threshold(calibration_real, alpha):
    """Return the frozen strict-greater threshold at target FPR alpha.

    With 1,000 distinct calibration scores, alpha=.05 selects the 51st-largest
    score, so exactly 50 calibration examples score strictly above it.
    """
    x = np.asarray(calibration_real, dtype=np.float64)
    require(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(), "invalid calibration scores")
    require(0.0 < alpha < 1.0, "alpha must be between zero and one")
    rank = min(len(x) - 1, int(math.floor(alpha * len(x))))
    return float(np.partition(x, len(x) - 1 - rank)[len(x) - 1 - rank])


def auc(real, fake):
    """Mann-Whitney AUROC with half credit for ties."""
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    require(real.ndim == fake.ndim == 1 and len(real) and len(fake), "empty AUROC group")
    require(np.isfinite(real).all() and np.isfinite(fake).all(), "nonfinite AUROC input")
    sorted_real = np.sort(real)
    left = np.searchsorted(sorted_real, fake, side="left")
    right = np.searchsorted(sorted_real, fake, side="right")
    return float(np.mean((left + 0.5 * (right - left)) / len(real)))


def equal_fpr_recall(real, fake, alpha):
    """Recall at exactly alpha empirical real FPR, linearly sharing a tie."""
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    require(real.ndim == fake.ndim == 1 and len(real) and len(fake), "empty matched-FPR group")
    require(np.isfinite(real).all() and np.isfinite(fake).all(), "nonfinite matched-FPR input")
    require(0.0 < alpha < 1.0, "alpha must be between zero and one")
    budget = alpha * len(real)
    ordered = np.sort(real)[::-1]
    cut = float(ordered[max(0, min(len(ordered) - 1, int(math.ceil(budget)) - 1))])
    n_above = int(np.count_nonzero(real > cut))
    n_tied = int(np.count_nonzero(real == cut))
    fraction = min(1.0, max(0.0, (budget - n_above) / n_tied))
    return float((np.count_nonzero(fake > cut) + fraction * np.count_nonzero(fake == cut)) / len(fake))


def classifications(logits, cutoff):
    x = np.asarray(logits, dtype=np.float64)
    require(x.ndim == 1 and np.isfinite(x).all() and np.isfinite(cutoff), "invalid classifications")
    return x > cutoff


def confusion_counts(logits, labels, cutoff):
    pred = classifications(logits, cutoff)
    y = np.asarray(labels)
    require(y.shape == pred.shape and set(np.unique(y).tolist()) <= {0, 1}, "invalid labels")
    real = y == 0
    fake = y == 1
    return {
        "false_positives": int(np.count_nonzero(pred & real)),
        "real_n": int(np.count_nonzero(real)),
        "true_positives": int(np.count_nonzero(pred & fake)),
        "fake_n": int(np.count_nonzero(fake)),
    }


def rates_for_groups(logits, rows, cutoff, alpha=.05):
    """Per-source integer counts plus equal-FPR and AUROC diagnostics.

    rows must already be ordered/aligned with logits. Each source has the same
    K400 real pool and its own fake pool; real counts are not multiplied.
    """
    x = np.asarray(logits, dtype=np.float64)
    require(len(rows) == len(x), "row/logit length mismatch")
    real_mask = np.array([r["label"] == 0 for r in rows], dtype=bool)
    real = x[real_mask]
    require(len(real), "no real development samples")
    groups = {}
    sources = sorted({r["generator"] for r in rows if r["label"] == 1})
    for source in sources:
        fake_mask = np.array([r["label"] == 1 and r["generator"] == source for r in rows], dtype=bool)
        fake = x[fake_mask]
        require(len(fake), f"empty fake source {source}")
        groups[source] = {
            "hit": int(np.count_nonzero(fake > cutoff)),
            "n": int(len(fake)),
            "recall": float(np.mean(fake > cutoff)),
            "equal_fpr_recall": equal_fpr_recall(real, fake, alpha),
            "auc": auc(real, fake),
        }
    false_positives = int(np.count_nonzero(real > cutoff))
    return {
        "false_positives": false_positives,
        "real_n": int(len(real)),
        "fpr": float(false_positives / len(real)),
        "groups": groups,
        "macro_recall": float(np.mean([v["recall"] for v in groups.values()])),
        "macro_equal_fpr_recall": float(np.mean([v["equal_fpr_recall"] for v in groups.values()])),
        "macro_auc": float(np.mean([v["auc"] for v in groups.values()])),
    }


def paired_transition(clean_logits, changed_logits, ids, labels, cutoff):
    """Confusion-transition counts on the same IDs at one frozen threshold."""
    a = np.asarray(clean_logits, dtype=np.float64)
    b = np.asarray(changed_logits, dtype=np.float64)
    ids = np.asarray(ids)
    y = np.asarray(labels)
    require(a.shape == b.shape == ids.shape == y.shape, "paired transition alignment mismatch")
    require(len(set(ids.tolist())) == len(ids), "duplicate paired ID")
    pa, pb = classifications(a, cutoff), classifications(b, cutoff)
    real, fake = y == 0, y == 1
    return {
        "real": {
            "both_correct": int(np.count_nonzero(real & ~pa & ~pb)),
            "new_false_positive": int(np.count_nonzero(real & ~pa & pb)),
            "corrected_false_positive": int(np.count_nonzero(real & pa & ~pb)),
            "both_wrong": int(np.count_nonzero(real & pa & pb)),
            "n": int(np.count_nonzero(real)),
        },
        "fake": {
            "both_correct": int(np.count_nonzero(fake & pa & pb)),
            "new_false_negative": int(np.count_nonzero(fake & pa & ~pb)),
            "corrected_false_negative": int(np.count_nonzero(fake & ~pa & pb)),
            "both_wrong": int(np.count_nonzero(fake & ~pa & ~pb)),
            "n": int(np.count_nonzero(fake)),
        },
    }


def rescue_counts(semantic, temporal, fusion, labels, semantic_cutoff, temporal_cutoff, fusion_cutoff):
    """Per-item rescue and fusion-new-error counts for aligned branches."""
    s = classifications(semantic, semantic_cutoff)
    t = classifications(temporal, temporal_cutoff)
    f = classifications(fusion, fusion_cutoff)
    y = np.asarray(labels)
    require(s.shape == t.shape == f.shape == y.shape, "rescue alignment mismatch")
    fake, real = y == 1, y == 0
    return {
        "semantic_only_correct_fake": int(np.count_nonzero(fake & s & ~t)),
        "temporal_only_correct_fake": int(np.count_nonzero(fake & ~s & t)),
        "fusion_new_false_negative": int(np.count_nonzero(fake & ~f & (s | t))),
        "fusion_new_false_positive": int(np.count_nonzero(real & f & (~s | ~t))),
        "fusion_corrected_false_negative": int(np.count_nonzero(fake & ~s & f)),
        "fusion_corrected_false_positive": int(np.count_nonzero(real & s & ~f)),
    }


def paired_contrasts(metrics):
    """Compute same-seed, same-view cell contrasts before any averaging.

    metrics is a mapping seed -> view -> arm -> scalar. Required arms:
    O, S, T, C for both D and C (the plan's OD/SD/TD and OC/SC/TC).
    """
    out = {}
    for seed, views in metrics.items():
        out[seed] = {}
        for view, arms in views.items():
            required = ("OD", "OC", "SD", "SC", "TD", "TC")
            require(all(k in arms for k in required), f"missing contrast arm for {seed}/{view}")
            gd = arms["TD"] - arms["SD"]
            gc = arms["TC"] - arms["SC"]
            out[seed][view] = {
                "TD_minus_SD": gd,
                "TC_minus_SC": gc,
                "I": gd - gc,
                "S_minus_O_D": arms["SD"] - arms["OD"],
                "S_minus_O_C": arms["SC"] - arms["OC"],
                "T_minus_O_D": arms["TD"] - arms["OD"],
                "T_minus_O_C": arms["TC"] - arms["OC"],
            }
    return out


def percentile_interval(values, confidence=.95):
    x = np.asarray(values, dtype=np.float64)
    require(x.ndim == 1 and len(x) > 1 and np.isfinite(x).all(), "invalid bootstrap values")
    tail = (1.0 - confidence) / 2.0
    return [float(np.quantile(x, tail)), float(np.quantile(x, 1.0 - tail))]
