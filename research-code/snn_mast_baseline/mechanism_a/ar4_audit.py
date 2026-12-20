"""Independent recount of A-R4's preregistered effects from sealed cell files."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


RUN_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")
VARIANTS = ("N", "S", "T", "U", "I")
VERSIONS = ("O", *VARIANTS)
ORDER_T = (0, 4, 1, 5, 2, 6, 3, 7)
TOLERANCE = 1e-12


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def independent_q(gates, remove_mean=True):
    x = np.asarray(gates, dtype=np.float64).reshape(-1, 8, 14, 14)
    if remove_mean:
        x = np.clip(x - np.mean(x, axis=(2, 3), keepdims=True), 0.0, None)
    totals = np.sum(x, axis=(2, 3), keepdims=True)
    return np.divide(x, totals, out=np.zeros_like(x), where=totals > 1e-12)


def independent_neighborhood(gates, *, remove_mean=True, shift_previous=0, frame_order=None, same_cell=False):
    q = independent_q(gates, remove_mean=remove_mean)
    if frame_order is not None:
        q = q[:, frame_order]
    previous = q[:, :-1]
    if shift_previous:
        previous = np.concatenate(
            (previous[..., -shift_previous:], previous[..., :-shift_previous]), axis=-1
        )
    if same_cell:
        return np.sum(q[:, 1:] * previous, axis=(2, 3)).mean(axis=1)
    extended = np.pad(previous, ((0, 0), (0, 0), (1, 1), (1, 1)))
    overlap = np.zeros_like(previous)
    for row_shift in (-1, 0, 1):
        row_slice = slice(1 + row_shift, 1 + row_shift + 14)
        for col_shift in (-1, 0, 1):
            col_slice = slice(1 + col_shift, 1 + col_shift + 14)
            overlap += extended[:, :, row_slice, col_slice]
    return np.sum(q[:, 1:] * overlap, axis=(2, 3)).mean(axis=1)


def independent_variants(gates):
    order = np.asarray(ORDER_T, dtype=np.int64)
    return {
        "N": independent_neighborhood(gates),
        "S": independent_neighborhood(gates, shift_previous=7),
        "T": independent_neighborhood(gates, frame_order=order),
        "U": independent_neighborhood(gates, remove_mean=False),
        "I": independent_neighborhood(gates, same_cell=True),
    }


def rate(scores, cuts, weights):
    thresholds = np.asarray(cuts, dtype=np.float64)[:, None]
    return np.sum(weights * (np.asarray(scores)[None, :] > thresholds), axis=1) / len(scores)


def bootstrap_cuts(scores, weights, rank):
    x = np.asarray(scores)
    descending = np.argsort(-x, kind="stable")
    counts = np.cumsum(weights[:, descending], axis=1, dtype=np.int64)
    positions = np.argmax(counts >= rank, axis=1)
    return x[descending[positions]]


def same_fpr(scores, weights):
    scores = np.asarray(scores)
    real = scores[0]
    order = np.argsort(-real, kind="stable")
    values = real[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    groups = np.add.reduceat(weights[:, order], starts, axis=1)
    cumulative = np.cumsum(groups, axis=1)
    target = 0.05 * len(real)
    selected = np.argmax(cumulative >= target, axis=1)
    rows = np.arange(len(weights))
    fraction = 1.0 - (cumulative[rows, selected] - target) / groups[rows, selected]
    cutoffs = -(-values[starts[selected]])
    result = []
    for item in scores:
        strict = rate(item, cutoffs, weights)
        ties = np.sum(weights * (item[None, :] == cutoffs[:, None]), axis=1) / len(item)
        result.append(strict + fraction * ties)
    out = np.stack(result)
    if not np.allclose(out[0], 0.05, rtol=0, atol=1e-12):
        raise ValueError("Independent equal-FPR construction")
    return out


def auc_rank(negative, positive):
    """Independent rank-sum AUROC with half credit for ties."""
    neg = np.asarray(negative, dtype=np.float64)
    pos = np.asarray(positive, dtype=np.float64)
    if (
        neg.ndim != 1
        or pos.ndim != 1
        or not len(neg)
        or not len(pos)
        or not np.isfinite(neg).all()
        or not np.isfinite(pos).all()
    ):
        raise ValueError("AUROC requires finite nonempty score vectors")
    values = np.concatenate((neg, pos))
    labels = np.concatenate((
        np.zeros(len(neg), dtype=np.int8),
        np.ones(len(pos), dtype=np.int8),
    ))
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1]
    neg_counts = np.add.reduceat(1 - sorted_labels, starts)
    pos_counts = np.add.reduceat(sorted_labels, starts)
    lower_neg = np.cumsum(neg_counts, dtype=np.int64) - neg_counts
    twice = np.sum((2 * lower_neg + neg_counts) * pos_counts, dtype=np.int64)
    return float(twice / (2 * len(neg) * len(pos)))


def summarize(individual_seed_draws, seed_weights):
    x = np.asarray(individual_seed_draws, dtype=np.float64)
    point = float(x[:, 0].mean())
    draw_means = np.sum(seed_weights[1:] * x[:, 1:].T, axis=1) / len(x)
    return {
        "point": point,
        "ci95": np.quantile(draw_means, (0.025, 0.975)).tolist(),
        "by_seed": x[:, 0].tolist(),
        "leave_one_out": ((x[:, 0].sum() - x[:, 0]) / (len(x) - 1)).tolist(),
    }


def close(a, b, label):
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or not np.isfinite(xa).all() or not np.isfinite(xb).all():
        raise ValueError(f"Invalid independent comparison: {label}")
    difference = float(np.max(np.abs(xa - xb))) if xa.size else 0.0
    if difference > TOLERANCE:
        raise ValueError(f"Independent result mismatch {label}: {difference}")
    return difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("/root/autodl-tmp/cvpr27"))
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    root = args.project / RUN_REL
    report_path = root / "analysis.json"
    out_path = root / "independent-audit.json"
    if out_path.exists():
        raise FileExistsError("Independent audit output already exists")
    result = json.loads(report_path.read_text())
    fit_seal_path = root / "fit-seal.json"
    fit = json.loads(fit_seal_path.read_text())
    if (root / "fit-seal.sha256").read_text().split()[0] != sha(fit_seal_path):
        raise ValueError("Fit seal SHA mismatch")
    if result["fit_seal_sha256"] != sha(fit_seal_path):
        raise ValueError("Analysis is not bound to the sealed training fit")

    rng = np.random.default_rng(202612171)
    admission = json.loads((root / "input-admission.json").read_text())
    admitted_development_indices = np.asarray(
        admission["development_indices_993"], dtype=np.int64
    )
    max_difference = 0.0
    panels = {}
    for panel_name in ("989", "993"):
        n = int(panel_name)
        layout = np.asarray(
            admission["panels"][panel_name]["layout_positions_in_development_993"],
            dtype=np.int64,
        )
        draws = 4000

        def sample(size):
            return np.vstack((
                np.ones((1, size), dtype=np.int64),
                rng.multinomial(size, np.full(size, 1 / size), size=draws),
            ))

        aw = sample(n)
        cw = sample(400)
        sw = sample(len(SEEDS))
        fixed, recal, equal, auc, transition_counts = {}, {}, {}, {}, {}

        for si, seed in enumerate(SEEDS):
            for source in SOURCES:
                for arm in ARMS:
                    name = f"{seed}-{source}-{arm}-D"
                    artifact = root / "cells" / f"{name}.npz"
                    receipt = json.loads(artifact.with_suffix(".json").read_text())
                    if sha(artifact) != receipt["artifact_sha256"]:
                        raise ValueError(f"Independent audit cell hash mismatch: {name}")
                    with np.load(artifact, allow_pickle=False) as data:
                        gates = data["dev_gates"]
                        dev_indices = data["dev_indices"]
                        labels = data["dev_labels"]
                        original = data["dev_o"].astype(np.float64)
                        cal_o = data["calibration_o"].astype(np.float64)
                        cal_gates = data["calibration_gates"]
                    if not np.array_equal(dev_indices, admitted_development_indices):
                        raise ValueError(f"Independent row order mismatch: {name}")
                    scores_by_version = {"O": original}
                    calibrated_cut_draws = {}
                    scalars_dev = independent_variants(gates)
                    scalars_cal = independent_variants(cal_gates)
                    fit_record = fit["training_fit"][name]
                    cal_scores_by_version = {"O": cal_o}
                    for variant in ("N", "S", "T", "U", "I"):
                        f = fit_record[variant]
                        if f["degenerate_scale"]:
                            zd = np.zeros(len(original), dtype=np.float64)
                            zc = np.zeros(len(cal_o), dtype=np.float64)
                        else:
                            zd = (scalars_dev[variant] - f["mean"]) / f["std"]
                            zc = (scalars_cal[variant] - f["mean"]) / f["std"]
                        scores_by_version[variant] = original + f["beta"] * zd
                        cal_scores_by_version[variant] = cal_o + f["beta"] * zc

                    for version, version_scores in scores_by_version.items():
                        cal_version = cal_scores_by_version[version]
                        for rank_name, rank in (("5", 21), ("1", 5)):
                            fixed_cut = float(np.sort(cal_version)[-rank])
                            recal_cut_draws = bootstrap_cuts(cal_version, cw, rank)
                            calibrated_cut_draws[(version, rank_name)] = recal_cut_draws
                            for metric, role in (("real", 0), ("H", 1), ("W", 2)):
                                fixed[(seed, source, arm, version, f"fixed{rank_name}/{metric}")] = rate(
                                    version_scores[layout[role]],
                                    np.repeat(fixed_cut, len(aw)),
                                    aw,
                                )
                                recal[(seed, source, arm, version, f"recal{rank_name}/{metric}")] = rate(
                                    version_scores[layout[role]],
                                    recal_cut_draws,
                                    aw,
                                )
                        for target, role in (("H", 1), ("W", 2)):
                            auc[(seed, source, arm, version, target)] = auc_rank(
                                version_scores[layout[0]], version_scores[layout[role]]
                            )
                        if version != "O":
                            old_cut = float(np.sort(cal_scores_by_version["O"])[-21])
                            new_cut = float(np.sort(cal_version)[-21])
                            for target, role in (("H", 1), ("W", 2)):
                                old_flag = scores_by_version["O"][layout[role]] > old_cut
                                new_flag = version_scores[layout[role]] > new_cut
                                labels_role = labels[layout[role]].astype(bool)
                                transition_counts[
                                    (seed, source, arm, version, target, "recovered")
                                ] = int(np.count_nonzero(~old_flag & new_flag & labels_role))
                                transition_counts[
                                    (seed, source, arm, version, target, "new_miss")
                                ] = int(np.count_nonzero(old_flag & ~new_flag & labels_role))
                            old_real = scores_by_version["O"][layout[0]] > old_cut
                            new_real = version_scores[layout[0]] > new_cut
                            transition_counts[
                                (seed, source, arm, version, "real", "new_fp")
                            ] = int(np.count_nonzero(~old_real & new_real))
                            transition_counts[
                                (seed, source, arm, version, "real", "corrected_fp")
                            ] = int(np.count_nonzero(old_real & ~new_real))
                        equal_rates = same_fpr(
                            np.stack([version_scores[layout[i]] for i in range(3)]), aw
                        )
                        for metric, role in (("real", 0), ("H", 1), ("W", 2)):
                            equal[(seed, source, arm, version, f"equal5/{metric}")] = equal_rates[role]

        def per_seed_macro(values, version, arm, mode, metric):
            rows = []
            for seed in SEEDS:
                if metric == "held":
                    vals = []
                    for source, target in (("H", "W"), ("W", "H")):
                        item = values[(seed, source, arm, version, f"{mode}/{target}")]
                        vals.append(item)
                    rows.append((vals[0] + vals[1]) / 2)
                elif metric == "seen":
                    vals = []
                    for source, target in (("H", "H"), ("W", "W")):
                        vals.append(values[(seed, source, arm, version, f"{mode}/{target}")])
                    rows.append((vals[0] + vals[1]) / 2)
                else:
                    vals = [
                        values[(seed, source, arm, version, f"{mode}/real")]
                        for source in SOURCES
                    ]
                    rows.append((vals[0] + vals[1]) / 2)
            return np.stack(rows)

        for arm in ARMS:
            for variant in ("N", "S", "T", "U", "I"):
                for source in SOURCES:
                    delta = np.stack([
                        fixed[(seed, source, arm, variant, "fixed5/real")]
                        - fixed[(seed, source, arm, "O", "fixed5/real")]
                        for seed in SEEDS
                    ])
                    got = summarize(delta, sw)
                    expected = result["panels"][panel_name]["summary"][
                        f"{arm}/{variant}-O/{source}/fixed5/real"
                    ]
                    for key in ("point", "ci95", "by_seed", "leave_one_out"):
                        max_difference = max(
                            max_difference, close(got[key], expected[key], (panel_name, arm, variant, source, key))
                        )

                for mode, values in (("fixed5", fixed), ("recal5", recal),
                                     ("fixed1", fixed), ("recal1", recal)):
                    for metric in ("held", "seen"):
                        delta = per_seed_macro(values, variant, arm, mode, metric)
                        base = per_seed_macro(values, "O", arm, mode, metric)
                        got = summarize(delta - base, sw)
                        expected = result["panels"][panel_name]["summary"][
                            f"{arm}/{variant}-O/macro/{mode}/{metric}"
                        ]
                        for key in ("point", "ci95", "by_seed", "leave_one_out"):
                            max_difference = max(
                                max_difference,
                                close(got[key], expected[key],
                                      (panel_name, arm, variant, mode, metric, key)),
                            )

                equal_delta = per_seed_macro(equal, variant, arm, "equal5", "held")
                equal_base = per_seed_macro(equal, "O", arm, "equal5", "held")
                got = summarize(equal_delta - equal_base, sw)
                expected = result["panels"][panel_name]["summary"][
                    f"{arm}/{variant}-O/macro/equal5/held"
                ]
                for key in ("point", "ci95", "by_seed", "leave_one_out"):
                    max_difference = max(
                        max_difference,
                        close(got[key], expected[key], (panel_name, arm, variant, "equal5", key)),
                    )

                # Recompute the two predeclared spatial/time controls against N.
                if variant in ("S", "T", "I", "U"):
                    for source in SOURCES:
                        held_role = "W" if source == "H" else "H"
                        delta = np.stack([
                            (
                                fixed[(seed, source, arm, "N", f"fixed5/{held_role}")]
                                - fixed[(seed, source, arm, variant, f"fixed5/{held_role}")]
                            )
                            for seed in SEEDS
                        ])
                        got = summarize(delta, sw)
                        expected = result["panels"][panel_name]["summary"][
                            f"attribution/N-minus-{variant}/{arm}/{source}/fixed5/held"
                        ]
                        for key in ("point", "ci95", "by_seed", "leave_one_out"):
                            max_difference = max(
                                max_difference,
                                close(got[key], expected[key],
                                      (panel_name, arm, "N", variant, source, key)),
                            )

        for direction in SOURCES:
            target = "W" if direction == "H" else "H"
            direction_delta = np.stack([
                fixed[(seed, direction, "i1d1", "N", f"fixed5/{target}")]
                - fixed[(seed, direction, "i1d1", "O", f"fixed5/{target}")]
                for seed in SEEDS
            ])
            got = summarize(direction_delta, sw)
            expected = result["panels"][panel_name]["summary"][
                f"i1d1/N-O/{direction}/fixed5/held"
            ]
            for key in ("point", "ci95", "by_seed", "leave_one_out"):
                max_difference = max(
                    max_difference,
                    close(got[key], expected[key], (panel_name, direction, "primary_direction", key)),
                )

        # Discrete-minus-continuous correction interaction for N-O.
        disc = per_seed_macro(fixed, "N", "i1d1", "fixed5", "held") - per_seed_macro(
            fixed, "O", "i1d1", "fixed5", "held"
        )
        cont = per_seed_macro(fixed, "N", "i1d0", "fixed5", "held") - per_seed_macro(
            fixed, "O", "i1d0", "fixed5", "held"
        )
        got = summarize(disc - cont, sw)
        expected = result["panels"][panel_name]["summary"][
            "discrete_increment/N-O/macro/fixed5/cross"
        ]
        for key in ("point", "ci95", "by_seed", "leave_one_out"):
            max_difference = max(
                max_difference, close(got[key], expected[key], (panel_name, "discrete", key))
            )
        for direction in SOURCES:
            target = "W" if direction == "H" else "H"
            values = []
            for seed in SEEDS:
                disc_value = (
                    fixed[(seed, direction, "i1d1", "N", f"fixed5/{target}")]
                    - fixed[(seed, direction, "i1d1", "O", f"fixed5/{target}")]
                )
                cont_value = (
                    fixed[(seed, direction, "i1d0", "N", f"fixed5/{target}")]
                    - fixed[(seed, direction, "i1d0", "O", f"fixed5/{target}")]
                )
                values.append(disc_value - cont_value)
            got = summarize(np.stack(values), sw)
            expected = result["panels"][panel_name]["summary"][
                f"discrete_increment/N-O/{direction}/fixed5/held"
            ]
            for key in ("point", "ci95", "by_seed", "leave_one_out"):
                max_difference = max(
                    max_difference,
                    close(got[key], expected[key], (panel_name, direction, "discrete", key)),
                )

        checked = 0
        count_checked = 0
        by_seed_lookup = {
            (row["seed"], row["source"], row["arm"]): row
            for row in result["panels"][panel_name]["by_seed"]
        }
        for seed in SEEDS:
            for source in SOURCES:
                for arm in ARMS:
                    result_row = by_seed_lookup[(seed, source, arm)]
                    for variant in VERSIONS:
                        for target in ("H", "W"):
                            check = auc[(seed, source, arm, variant, target)]
                            expected_seed = result["panels"][panel_name]["by_seed"]
                            row = next(
                                row for row in expected_seed
                                if row["seed"] == seed and row["source"] == source and row["arm"] == arm
                            )
                            max_difference = max(
                                max_difference,
                                close(check, row["auroc"][variant][target],
                                      (panel_name, seed, source, arm, variant, target, "auc")),
                            )
                            checked += 1
                            if variant != "O":
                                stored = result_row["transitions_vs_O_counts"][variant]
                                for metric in ("recovered", "new_miss"):
                                    domain = "held" if target != source else "seen"
                                    key = f"{domain}_{target}_{metric}_count"
                                    count_checked += 1
                                    if transition_counts[
                                        (seed, source, arm, variant, target, metric)
                                    ] != stored[key]:
                                        raise ValueError(
                                            f"Independent transition integer mismatch: "
                                            f"{seed}/{source}/{arm}/{variant}/{target}/{metric}"
                                        )
                                if target == "H":
                                    for metric in ("new_fp", "corrected_fp"):
                                        count_checked += 1
                                        if transition_counts[
                                            (seed, source, arm, variant, "real", metric)
                                        ] != stored[f"real_{metric}_count"]:
                                            raise ValueError(
                                                f"Independent real transition integer mismatch: "
                                                f"{seed}/{source}/{arm}/{variant}/{metric}"
                                            )
        panels[panel_name] = {
            "key_statistics_recomputed": checked,
            "transition_integer_checks": count_checked,
            "maximum_absolute_difference": max_difference,
        }

    audit = {
        "status": "passed",
        "audit_code_sha": args.code_sha,
        "analysis_sha256": sha(report_path),
        "fit_seal_sha256": sha(fit_seal_path),
        "panels": panels,
        "maximum_absolute_difference": max_difference,
        "tolerance": TOLERANCE,
        "elapsed_cpu_seconds": time.perf_counter() - started,
    }
    out_path.write_text(json.dumps(audit, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
