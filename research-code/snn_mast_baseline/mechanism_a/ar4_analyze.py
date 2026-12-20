"""Frozen-threshold and paired-bootstrap evaluation for the sealed A-R4 fits."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ar4_gate import variants


RUN_REL = Path("runs/snn_ab_20261213_v1/mech_a/ar4_gate_neighborhood_v1")
SEEDS = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167)
SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")
VARIANTS = ("N", "S", "T", "U", "I")
VERSIONS = ("O", *VARIANTS)
TARGET_INDEX = {"H": 1, "W": 2}
OTHER_INDEX = {"H": 2, "W": 1}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rate_by_weights(scores, cuts, weights):
    values = np.asarray(scores)
    threshold = np.asarray(cuts, dtype=np.float64).reshape(-1, 1)
    flags = values[None, :] > threshold
    return np.einsum("dn,dn->d", flags, weights, optimize=True) / values.size


def calibration_cuts(scores, weights, rank):
    order = np.argsort(-np.asarray(scores), kind="stable")
    cumulative = np.cumsum(weights[:, order], axis=1, dtype=np.int32)
    indices = (cumulative < rank).sum(axis=1)
    return np.asarray(scores)[order[indices]]


def equal_fpr_rates(scores, weights, alpha=0.05):
    values = np.asarray(scores)
    real = values[0]
    n = len(real)
    order = np.argsort(-real, kind="stable")
    knots, starts = np.unique(-real[order], return_index=True)
    mass = np.add.reduceat(weights[:, order], starts, axis=1)
    cumulative = mass.cumsum(axis=1, dtype=np.int32)
    target = alpha * n
    chosen = np.argmax(cumulative >= target, axis=1)
    rows = np.arange(len(weights))
    tie_mass = mass[rows, chosen]
    portion = 1.0 - (cumulative[rows, chosen] - target) / tie_mass
    cut = -knots[chosen]
    result = []
    for row in values:
        strict = rate_by_weights(row, cut, weights)
        tied = np.einsum("dn,dn->d", weights, row[None, :] == cut[:, None], optimize=True) / n
        result.append(strict + portion * tied)
    output = np.stack(result)
    if not np.allclose(output[0], alpha, rtol=0, atol=1e-12):
        raise ValueError("Development equal-FPR threshold reconstruction")
    return output


def auc_rank(negative, positive):
    neg = np.asarray(negative, dtype=np.float64)
    pos = np.asarray(positive, dtype=np.float64)
    values = np.concatenate((neg, pos))
    labels = np.concatenate((np.zeros(len(neg), dtype=np.int8), np.ones(len(pos), dtype=np.int8)))
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0) + 1]
    neg_counts = np.add.reduceat(1 - sorted_labels, starts)
    pos_counts = np.add.reduceat(sorted_labels, starts)
    lower_neg = np.cumsum(neg_counts) - neg_counts
    twice = np.sum((2 * lower_neg + neg_counts) * pos_counts)
    return float(twice / (2 * len(neg) * len(pos)))


def summarize(seed_draws, seed_weights):
    matrix = np.asarray(seed_draws, dtype=np.float64)
    point = float(matrix[:, 0].mean())
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite bootstrap input")
    bootstrap_means = np.einsum(
        "ds,sd->d", seed_weights[1:], matrix[:, 1:], optimize=True
    ) / matrix.shape[0]
    return {
        "point": point,
        "ci95": np.quantile(bootstrap_means, (0.025, 0.975)).tolist(),
        "by_seed": matrix[:, 0].tolist(),
        "leave_one_out": ((matrix[:, 0].sum() - matrix[:, 0]) / (len(matrix) - 1)).tolist(),
    }


def confusion_transitions(before, after, labels):
    old = before > 0
    new = after > 0
    fake = labels.astype(bool)
    return {
        "recovered_false_negatives": (~old & new & fake).astype(np.int8),
        "new_false_negatives": (old & ~new & fake).astype(np.int8),
        "corrected_false_positives": (old & ~new & ~fake).astype(np.int8),
        "new_false_positives": (~old & new & ~fake).astype(np.int8),
    }


def derive_clip_diagnostics(gates):
    g = np.asarray(gates, dtype=np.float64).reshape(-1, 8, 14, 14)
    centered = np.maximum(g - g.mean(axis=(-2, -1), keepdims=True), 0.0)
    mass = centered.sum(axis=(-2, -1), keepdims=True)
    q = np.divide(centered, mass, out=np.zeros_like(centered), where=mass > 1e-12)
    border = np.zeros((14, 14), dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    outer = q[..., border].sum(axis=-1).mean(axis=1)
    low_frames = (mass.reshape(len(g), 8) <= 1e-12).mean(axis=1)
    cell_overlap = (q[:, 1:] * q[:, :-1]).sum(axis=(-2, -1)).mean(axis=1)
    return {
        "outer_border_mass_fraction": outer,
        "low_response_frame_fraction": low_frames,
        "same_cell_adjacent_overlap": cell_overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("/root/autodl-tmp/cvpr27"))
    parser.add_argument("--code-sha", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    root = args.project / RUN_REL
    output = root / "analysis.json"
    if output.exists():
        raise FileExistsError("A-R4 analysis output already exists")

    config = json.loads((root / "config.json").read_text())
    admission = json.loads((root / "input-admission.json").read_text())
    fit_path = root / "fit-seal.json"
    fit_seal = json.loads(fit_path.read_text())
    if (root / "fit-seal.sha256").read_text().split()[0] != sha(fit_path):
        raise ValueError("Fit seal digest mismatch")
    if fit_seal["input_admission_sha256"] != sha(root / "input-admission.json"):
        raise ValueError("Fit seal input identity mismatch")
    if fit_seal["configuration_sha256"] != sha(root / "config.json"):
        raise ValueError("Fit seal configuration mismatch")
    if fit_seal["fit_count"] != 280 or fit_seal["model_count"] != 56:
        raise ValueError("Incomplete fit seal")
    queue = json.loads((root / "queue-exit.json").read_text())
    if queue.get("exit_code") != 0:
        raise ValueError("Extraction queue has not passed")

    panels = {}
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    for panel_name in ("989", "993"):
        layout = np.asarray(
            admission["panels"][panel_name]["layout_positions_in_development_993"],
            dtype=np.int64,
        )
        n = int(panel_name)
        draws = int(config["bootstrap"]["draws"])

        def weights(size):
            random = rng.multinomial(size, np.full(size, 1 / size), size=draws)
            return np.vstack((np.ones((1, size), dtype=np.int64), random))

        ancestor_weights = weights(n)
        calibration_weights = weights(400)
        seed_weights = weights(len(SEEDS))
        sample_records = {}
        point_records = {}
        diagnostic_records = {}
        by_seed_cache = {}

        for seed in SEEDS:
            for source in SOURCES:
                for arm in ARMS:
                    name = f"{seed}-{source}-{arm}-D"
                    artifact = root / "cells" / f"{name}.npz"
                    cell_receipt = json.loads(artifact.with_suffix(".json").read_text())
                    if sha(artifact) != cell_receipt["artifact_sha256"]:
                        raise ValueError(f"Cell artifact changed before analysis: {name}")
                    with np.load(artifact, allow_pickle=False) as data:
                        dev_global = data["dev_indices"]
                        expected_dev_global = np.sort(
                            np.asarray(admission["development_indices_993"], dtype=np.int64)
                        )
                        if not np.array_equal(dev_global, expected_dev_global):
                            raise ValueError(f"Development row order changed: {name}")
                        if not np.array_equal(data["calibration_indices"], admission["calibration_indices"]):
                            raise ValueError(f"Calibration rows changed: {name}")
                        dev_scores = data["dev_o"].astype(np.float64)
                        dev_gates = data["dev_gates"]
                        dev_labels = data["dev_labels"].astype(np.int8)
                        cal_o = data["calibration_o"].astype(np.float64)
                        cal_gates = data["calibration_gates"]
                        train_gates = data["train_gates"]
                        train_o = data["train_o"].astype(np.float64)
                        train_y = data["train_labels"].astype(np.int8)
                        train_indices = data["train_indices"]
                        train_motion = data["train_pixel_motion"].astype(np.float64)
                        dev_motion = data["dev_pixel_motion"].astype(np.float64)
                        # Metadata is enough to validate the saved row order without loading media.
                        fit_record = fit_seal["training_fit"][name]
                        if fit_record["N"]["input_artifact_sha256"] != sha(artifact):
                            raise ValueError(f"Fit belongs to another cell artifact: {name}")

                        dev_variant_raw = variants(dev_gates)
                        cal_variant_raw = variants(cal_gates)
                        dev_variant_scores = {"O": dev_scores}
                        cal_variant_scores = {"O": cal_o}
                        for variant in VARIANTS:
                            fit = fit_record[variant]
                            if fit["degenerate_scale"]:
                                dev_z = np.zeros(len(dev_scores), dtype=np.float64)
                                cal_z = np.zeros(len(cal_o), dtype=np.float64)
                            else:
                                dev_z = (dev_variant_raw[variant] - fit["mean"]) / fit["std"]
                                cal_z = (cal_variant_raw[variant] - fit["mean"]) / fit["std"]
                            dev_variant_scores[variant] = dev_scores + fit["beta"] * dev_z
                            cal_variant_scores[variant] = cal_o + fit["beta"] * cal_z

                        # Each variant has its own observed calibration cut; bootstrap recalibration
                        # uses the same calibration row resample weights for every cell and version.
                        for variant in VERSIONS:
                            cal_score = cal_variant_scores[variant]
                            dev_score = dev_variant_scores[variant]
                            cuts = {}
                            for rank_name, rank in (("5", 21), ("1", 5)):
                                cuts[rank_name] = float(np.sort(cal_score)[-rank])
                                point_records[
                                    (seed, source, arm, variant, f"calibration/{rank_name}/threshold")
                                ] = cuts[rank_name]
                                point_records[
                                    (seed, source, arm, variant, f"calibration/{rank_name}/actual_fpr")
                                ] = float(np.mean(cal_score > cuts[rank_name]))
                                recal_cuts = calibration_cuts(cal_score, calibration_weights, rank)
                                rates_by_role = np.stack([
                                    rate_by_weights(
                                        dev_score[layout[role_index]],
                                        np.repeat(cuts[rank_name], len(ancestor_weights)),
                                        ancestor_weights,
                                    )
                                    for role_index in range(3)
                                ])
                                recal_rates = np.stack([
                                    rate_by_weights(dev_score[layout[role_index]], recal_cuts, ancestor_weights)
                                    for role_index in range(3)
                                ])
                                for mode, values in (("fixed", rates_by_role), ("recal", recal_rates)):
                                    for role_index, role in enumerate(("real", "H", "W")):
                                        sample_records[(seed, source, arm, variant, f"{mode}{rank_name}/{role}")] = values[role_index]
                                    seen_role = 1 if source == "H" else 2
                                    held_role = 2 if source == "H" else 1
                                    sample_records[(seed, source, arm, variant, f"{mode}{rank_name}/seen")] = values[seen_role]
                                    sample_records[(seed, source, arm, variant, f"{mode}{rank_name}/held")] = values[held_role]

                            # Same detector/source/model pool is used for the diagnostic equal-5% FPR point.
                            equal_rates = equal_fpr_rates(
                                np.stack([dev_score[layout[i]] for i in range(3)]),
                                ancestor_weights,
                            )
                            sample_records[(seed, source, arm, variant, "equal5/real")] = equal_rates[0]
                            seen_role = 1 if source == "H" else 2
                            held_role = 2 if source == "H" else 1
                            sample_records[(seed, source, arm, variant, "equal5/seen")] = equal_rates[seen_role]
                            sample_records[(seed, source, arm, variant, "equal5/held")] = equal_rates[held_role]
                            sample_records[(seed, source, arm, variant, "equal5/macro")] = (
                                sample_records[(seed, source, arm, variant, "equal5/seen")]
                                + sample_records[(seed, source, arm, variant, "equal5/held")]
                            ) / 2

                            # Fixed-threshold decision transitions are diagnostics with common
                            # ancestor weights; both versions use their independently frozen cuts.
                            if variant != "O":
                                old_cut = float(np.sort(cal_o)[-21])
                                new_cut = float(np.sort(cal_score)[-21])
                                for target, role_index in (("H", 1), ("W", 2)):
                                    ids = layout[role_index]
                                    old_pred = dev_variant_scores["O"][ids] > old_cut
                                    new_pred = dev_score[ids] > new_cut
                                    recovered = (~old_pred) & new_pred
                                    new_miss = old_pred & (~new_pred)
                                    sample_records[
                                        (seed, source, arm, variant, f"transition/{target}/recovered")
                                    ] = np.einsum(
                                        "dn,n->d", ancestor_weights, recovered, optimize=True
                                    ) / n
                                    sample_records[
                                        (seed, source, arm, variant, f"transition/{target}/new_miss")
                                    ] = np.einsum(
                                        "dn,n->d", ancestor_weights, new_miss, optimize=True
                                    ) / n
                                real_ids = layout[0]
                                old_fp = dev_variant_scores["O"][real_ids] > old_cut
                                new_fp = dev_score[real_ids] > new_cut
                                sample_records[
                                    (seed, source, arm, variant, "transition/real/new_fp")
                                ] = np.einsum(
                                    "dn,n->d", ancestor_weights, (~old_fp) & new_fp, optimize=True
                                ) / n
                                sample_records[
                                    (seed, source, arm, variant, "transition/real/corrected_fp")
                                ] = np.einsum(
                                    "dn,n->d", ancestor_weights, old_fp & (~new_fp), optimize=True
                                ) / n

                            # AUROC is a descriptive point estimate by target and seed.
                            for target, role_index in (("H", 1), ("W", 2)):
                                auc = auc_rank(dev_score[layout[0]], dev_score[layout[role_index]])
                                point_records[(seed, source, arm, variant, f"auroc/{target}")] = auc

                        base_threshold = float(np.sort(cal_o)[-21])
                        diag = derive_clip_diagnostics(dev_gates)
                        motion_edges = np.quantile(train_motion, (0.25, 0.50, 0.75))
                        motion_bins = np.searchsorted(motion_edges, dev_motion, side="right")
                        diagnostics_by_role = {}
                        for role_index, role in enumerate(("real", "H", "W")):
                            ids = layout[role_index]
                            diagnostics_by_role[role] = {}
                            for metric, values in diag.items():
                                diagnostics_by_role[role][metric] = {
                                    "mean": float(values[ids].mean()),
                                    "by_training_motion_quartile": [
                                        {
                                            "rows": int(np.count_nonzero(motion_bins[ids] == q)),
                                            "mean": (
                                                float(values[ids][motion_bins[ids] == q].mean())
                                                if np.any(motion_bins[ids] == q)
                                                else None
                                            ),
                                        }
                                        for q in range(4)
                                    ],
                                }
                            diagnostics_by_role[role]["pixel_motion_proxy"] = {
                                "mean": float(dev_motion[ids].mean()),
                                "by_training_motion_quartile": [
                                    {
                                        "rows": int(np.count_nonzero(motion_bins[ids] == q)),
                                        "mean": (
                                            float(dev_motion[ids][motion_bins[ids] == q].mean())
                                            if np.any(motion_bins[ids] == q)
                                            else None
                                        ),
                                    }
                                    for q in range(4)
                                ],
                            }
                        diagnostic_records[(seed, source, arm)] = {
                            "training_motion_quartile_edges": motion_edges.tolist(),
                            "development_by_role": diagnostics_by_role,
                            "training_pixel_motion_mean": float(train_motion.mean()),
                        }
                        by_seed_cache[(seed, source, arm)] = {
                            "dev_global_indices_sha256": hashlib.sha256(
                                np.asarray(dev_global, dtype="<i8").tobytes()
                            ).hexdigest(),
                            "train_indices_sha256": hashlib.sha256(
                                np.asarray(train_indices, dtype="<i8").tobytes()
                            ).hexdigest(),
                            "baseline_threshold_5": base_threshold,
                            "train_rows": int(len(train_o)),
                            "train_label_counts": {
                                "real": int(np.count_nonzero(train_y == 0)),
                                "fake": int(np.count_nonzero(train_y == 1)),
                            },
                        }

        # Summaries first: seed-paired bootstrap draws share ancestor/calibration/seed weights.
        def get_summary(source, arm, version, metric):
            if metric in ("held_macro", "seen_macro"):
                role = "held" if metric == "held_macro" else "seen"
                h = sample_records[(slice(None), "H", arm, version, f"fixed5/{role}")]
                w = sample_records[(slice(None), "W", arm, version, f"fixed5/{role}")]
                return h, w
            raise KeyError(metric)

        # The stored point tables include per-source metrics and key within-cell deltas.
        # Build seed × (point + 4000 draws) arrays for each aggregate statistic.
        panel_summary = {}
        panel_seed_rows = []
        keys = sorted({key[4] for key in sample_records})
        for arm in ARMS:
            for variant in VERSIONS:
                for mode in ("fixed5", "recal5", "fixed1", "recal1", "equal5"):
                    for metric in ("real", "seen", "held"):
                        for source in SOURCES:
                            record_key = "equal5/" + metric if mode == "equal5" else f"{mode}/{metric}"
                            matrix = np.stack([
                                sample_records[(seed, source, arm, variant, record_key)]
                                for seed in SEEDS
                            ])
                            summary = summarize(matrix, seed_weights)
                            panel_summary[f"{arm}/{variant}/{source}/{mode}/{metric}"] = summary

                # Equal-weight macro recall across the two directions.
                for mode in ("fixed5", "recal5", "fixed1", "recal1", "equal5"):
                    record_mode = "equal5" if mode == "equal5" else mode
                    held = np.stack([
                        (
                            sample_records[(seed, "H", arm, variant, f"{record_mode}/held")]
                            + sample_records[(seed, "W", arm, variant, f"{record_mode}/held")]
                        ) / 2
                        for seed in SEEDS
                    ])
                    seen = np.stack([
                        (
                            sample_records[(seed, "H", arm, variant, f"{record_mode}/seen")]
                            + sample_records[(seed, "W", arm, variant, f"{record_mode}/seen")]
                        ) / 2
                        for seed in SEEDS
                    ])
                    panel_summary[f"{arm}/{variant}/macro/{mode}/held"] = summarize(held, seed_weights)
                    panel_summary[f"{arm}/{variant}/macro/{mode}/seen"] = summarize(seen, seed_weights)
                    panel_summary[f"{arm}/{variant}/macro/{mode}/cross"] = summarize(held, seed_weights)

        # Compare each version with O at the same threshold protocol and same detector cell.
        for arm in ARMS:
            for variant in VARIANTS:
                for source in SOURCES:
                    for mode in ("fixed5", "recal5", "fixed1", "recal1", "equal5"):
                        record_mode = "equal5" if mode == "equal5" else mode
                        for role_metric in ("real", "seen", "held"):
                            delta = np.stack([
                                sample_records[(seed, source, arm, variant, f"{record_mode}/{role_metric}")]
                                - sample_records[(seed, source, arm, "O", f"{record_mode}/{role_metric}")]
                                for seed in SEEDS
                            ])
                            panel_summary[f"{arm}/{variant}-O/{source}/{mode}/{role_metric}"] = summarize(
                                delta, seed_weights
                            )
                for mode in ("fixed5", "recal5", "fixed1", "recal1", "equal5"):
                    record_mode = "equal5" if mode == "equal5" else mode
                    held_delta = np.stack([
                        (
                            sample_records[(seed, "H", arm, variant, f"{record_mode}/held")]
                            - sample_records[(seed, "H", arm, "O", f"{record_mode}/held")]
                            + sample_records[(seed, "W", arm, variant, f"{record_mode}/held")]
                            - sample_records[(seed, "W", arm, "O", f"{record_mode}/held")]
                        ) / 2 for seed in SEEDS
                    ])
                    seen_delta = np.stack([
                        (
                            sample_records[(seed, "H", arm, variant, f"{record_mode}/seen")]
                            - sample_records[(seed, "H", arm, "O", f"{record_mode}/seen")]
                            + sample_records[(seed, "W", arm, variant, f"{record_mode}/seen")]
                            - sample_records[(seed, "W", arm, "O", f"{record_mode}/seen")]
                        ) / 2 for seed in SEEDS
                    ])
                    panel_summary[f"{arm}/{variant}-O/macro/{mode}/held"] = summarize(held_delta, seed_weights)
                    panel_summary[f"{arm}/{variant}-O/macro/{mode}/seen"] = summarize(seen_delta, seed_weights)
                    panel_summary[f"{arm}/{variant}-O/macro/{mode}/cross"] = summarize(held_delta, seed_weights)

        for variant in VARIANTS:
            snn_delta = np.stack([
                (
                    sample_records[(seed, "H", "i1d1", variant, "fixed5/held")]
                    - sample_records[(seed, "H", "i1d1", "O", "fixed5/held")]
                    + sample_records[(seed, "W", "i1d1", variant, "fixed5/held")]
                    - sample_records[(seed, "W", "i1d1", "O", "fixed5/held")]
                ) / 2 for seed in SEEDS
            ])
            cont_delta = np.stack([
                (
                    sample_records[(seed, "H", "i1d0", variant, "fixed5/held")]
                    - sample_records[(seed, "H", "i1d0", "O", "fixed5/held")]
                    + sample_records[(seed, "W", "i1d0", variant, "fixed5/held")]
                    - sample_records[(seed, "W", "i1d0", "O", "fixed5/held")]
                ) / 2 for seed in SEEDS
            ])
            panel_summary[f"discrete_increment/{variant}-O/macro/fixed5/cross"] = summarize(
                snn_delta - cont_delta, seed_weights
            )
            for source in SOURCES:
                snn_direction = np.stack([
                    sample_records[(seed, source, "i1d1", variant, "fixed5/held")]
                    - sample_records[(seed, source, "i1d1", "O", "fixed5/held")]
                    for seed in SEEDS
                ])
                cont_direction = np.stack([
                    sample_records[(seed, source, "i1d0", variant, "fixed5/held")]
                    - sample_records[(seed, source, "i1d0", "O", "fixed5/held")]
                    for seed in SEEDS
                ])
                panel_summary[
                    f"discrete_increment/{variant}-O/{source}/fixed5/held"
                ] = summarize(snn_direction - cont_direction, seed_weights)

        # Prespecified attribution contrasts: N against each readout control.
        for arm in ARMS:
            for control in ("S", "T", "U", "I"):
                for source in SOURCES:
                    pair_delta = np.stack([
                        sample_records[(seed, source, arm, "N", "fixed5/held")]
                        - sample_records[(seed, source, arm, control, "fixed5/held")]
                        for seed in SEEDS
                    ])
                    panel_summary[f"attribution/N-minus-{control}/{arm}/{source}/fixed5/held"] = summarize(
                        pair_delta, seed_weights
                    )
                pair_macro = np.stack([
                    (
                        sample_records[(seed, "H", arm, "N", "fixed5/held")]
                        - sample_records[(seed, "H", arm, control, "fixed5/held")]
                        + sample_records[(seed, "W", arm, "N", "fixed5/held")]
                        - sample_records[(seed, "W", arm, control, "fixed5/held")]
                    ) / 2 for seed in SEEDS
                ])
                panel_summary[f"attribution/N-minus-{control}/{arm}/macro/fixed5/held"] = summarize(
                    pair_macro, seed_weights
                )

        for arm in ARMS:
            for variant in VARIANTS:
                for source in SOURCES:
                    target = "W" if source == "H" else "H"
                    transition_records = {}
                    for transition_name in ("recovered", "new_miss"):
                        matrix = np.stack([
                            sample_records[
                                (seed, source, arm, variant, f"transition/{target}/{transition_name}")
                            ]
                            for seed in SEEDS
                        ])
                        transition_records[transition_name] = summarize(matrix, seed_weights)
                    panel_summary[
                        f"transitions/{variant}-O/{arm}/train-{source}/held-{target}/recovered"
                    ] = transition_records["recovered"]
                    panel_summary[
                        f"transitions/{variant}-O/{arm}/train-{source}/held-{target}/new_miss"
                    ] = transition_records["new_miss"]
                    for transition_name in ("new_fp", "corrected_fp"):
                        matrix = np.stack([
                            sample_records[
                                (seed, source, arm, variant, f"transition/real/{transition_name}")
                            ]
                            for seed in SEEDS
                        ])
                        panel_summary[
                            f"transitions/{variant}-O/{arm}/train-{source}/real/{transition_name}"
                        ] = summarize(matrix, seed_weights)

                for direction in SOURCES:
                    target = "W" if direction == "H" else "H"
                    by_seed_auc = [
                        point_records[(seed, direction, arm, variant, f"auroc/{target}")]
                        for seed in SEEDS
                    ]
                    panel_summary[f"auroc/{variant}/{arm}/train-{direction}/held-{target}"] = {
                        "mean": float(np.mean(by_seed_auc)),
                        "by_seed": by_seed_auc,
                        "leave_one_out": [
                            float((sum(by_seed_auc) - value) / (len(by_seed_auc) - 1))
                            for value in by_seed_auc
                        ],
                        "scope": "descriptive development AUROC; no AUROC bootstrap interval",
                    }

        # Per-seed point estimates, fit values, transitions, and AUROC remain small relative to raw gates.
        for seed in SEEDS:
            for source in SOURCES:
                for arm in ARMS:
                    name = f"{seed}-{source}-{arm}-D"
                    fit_record = fit_seal["training_fit"][name]
                    transition_points = {}
                    for variant in VARIANTS:
                        transition_points[variant] = {}
                        for target in SOURCES:
                            for metric in ("recovered", "new_miss"):
                                rate = sample_records[
                                    (
                                        seed,
                                        source,
                                        arm,
                                        variant,
                                        f"transition/{target}/{metric}",
                                    )
                                ][0]
                                domain = "held" if target != source else "seen"
                                transition_points[variant][f"{domain}_{target}_{metric}_count"] = int(
                                    round(rate * n)
                                )
                        for metric in ("new_fp", "corrected_fp"):
                            rate = sample_records[
                                (seed, source, arm, variant, f"transition/real/{metric}")
                            ][0]
                            transition_points[variant][f"real_{metric}_count"] = int(round(rate * n))
                    entry = {
                        "seed": seed,
                        "source": source,
                        "arm": arm,
                        "fit": fit_record,
                        "metrics": {
                            version: {
                                mode_metric: float(
                                    sample_records[(seed, source, arm, version, mode_metric)][0]
                                )
                                for mode_metric in (
                                    "fixed5/real", "fixed5/seen", "fixed5/held",
                                    "fixed1/real", "fixed1/seen", "fixed1/held",
                                    "recal5/real", "recal5/seen", "recal5/held",
                                    "equal5/real", "equal5/seen", "equal5/held",
                                )
                            }
                            for version in VERSIONS
                        },
                        "auroc": {
                            version: {
                                target: point_records[(seed, source, arm, version, f"auroc/{target}")]
                                for target in ("H", "W")
                            } for version in VERSIONS
                        },
                        "calibration": {
                            version: {
                                rank_name: {
                                    "threshold": point_records[
                                        (seed, source, arm, version, f"calibration/{rank_name}/threshold")
                                    ],
                                    "actual_false_positive_rate": point_records[
                                        (seed, source, arm, version, f"calibration/{rank_name}/actual_fpr")
                                    ],
                                }
                                for rank_name in ("5", "1")
                            }
                            for version in VERSIONS
                        },
                        "diagnostics": diagnostic_records[(seed, source, arm)],
                        "input_rows": by_seed_cache[(seed, source, arm)],
                        "transitions_vs_O_counts": transition_points,
                    }
                    panel_seed_rows.append(entry)

        # Group seed contributions as one engineering pilot seed and the remaining 13.
        grouped_seed_contributions = {"seed_101": {}, "remaining_13_seeds": {}}
        for arm in ARMS:
            for variant in VARIANTS:
                for source in SOURCES:
                    for metric in ("recovered", "new_miss"):
                        metric_key = f"transition/{('W' if source == 'H' else 'H')}/{metric}"
                        pilot_key = (101, source, arm, variant, metric_key)
                        pilot_rate = float(sample_records[pilot_key][0])
                        other_rates = [
                            float(sample_records[(seed, source, arm, variant, metric_key)][0])
                            for seed in SEEDS if seed != 101
                        ]
                        grouped_seed_contributions["seed_101"][
                            f"{arm}/{variant}/{source}/{metric}"
                        ] = int(round(pilot_rate * n))
                        grouped_seed_contributions["remaining_13_seeds"][
                            f"{arm}/{variant}/{source}/{metric}"
                        ] = int(round(sum(other_rates) * n))

        main_key = "i1d1/N-O/macro/fixed5/held"
        primary_delta = panel_summary[main_key]
        directional_deltas = {
            source: panel_summary[f"i1d1/N-O/{source}/fixed5/held"]["point"]
            for source in SOURCES
        }
        source_fpr_deltas = {
            source: panel_summary[f"i1d1/N-O/{source}/fixed5/real"]["point"]
            for source in SOURCES
        }
        same_domain_delta = panel_summary["i1d1/N-O/macro/fixed5/seen"]["point"]
        equal_fpr_delta = panel_summary["i1d1/N-O/macro/equal5/held"]["point"]
        recalibrated_delta = panel_summary["i1d1/N-O/macro/recal5/held"]["point"]
        net_held_recovered = {}
        for source in SOURCES:
            target = "W" if source == "H" else "H"
            recovered_count = 0
            new_miss_count = 0
            for seed in SEEDS:
                recovered_rate = sample_records[
                    (seed, source, "i1d1", "N", f"transition/{target}/recovered")
                ][0]
                miss_rate = sample_records[
                    (seed, source, "i1d1", "N", f"transition/{target}/new_miss")
                ][0]
                recovered_count += int(round(recovered_rate * n))
                new_miss_count += int(round(miss_rate * n))
            net_held_recovered[source] = {
                "recovered": recovered_count,
                "new_miss": new_miss_count,
                "net": recovered_count - new_miss_count,
            }
        net_false_positives = {}
        for source in SOURCES:
            new_fp_count = 0
            corrected_fp_count = 0
            for seed in SEEDS:
                new_fp_count += int(round(sample_records[
                    (seed, source, "i1d1", "N", "transition/real/new_fp")
                ][0] * n))
                corrected_fp_count += int(round(sample_records[
                    (seed, source, "i1d1", "N", "transition/real/corrected_fp")
                ][0] * n))
            net_false_positives[source] = {
                "new_false_positives": new_fp_count,
                "corrected_false_positives": corrected_fp_count,
                "net": new_fp_count - corrected_fp_count,
            }
        primary_conditions = {
            "point_gain_at_least_2pp": primary_delta["point"] >= 0.02,
            "paired_ci95_lower_above_zero": primary_delta["ci95"][0] > 0.0,
            "both_directions_positive": all(value > 0.0 for value in directional_deltas.values()),
            "each_source_fpr_increase_at_most_0_5pp": all(
                value <= 0.005 for value in source_fpr_deltas.values()
            ),
            "same_domain_macro_change_at_least_minus_2pp": same_domain_delta >= -0.02,
            "equal_measured_fpr_point_positive": equal_fpr_delta > 0.0,
            "recalibrated_5_percent_point_positive": recalibrated_delta > 0.0,
            "net_cross_domain_recoveries_at_least_554": sum(
                value["net"] for value in net_held_recovered.values()
            ) >= 554,
            "each_source_net_false_positive_increase_at_most_69": all(
                value["net"] <= 69 for value in net_false_positives.values()
            ),
        }
        primary_conditions["sensitivity_993_point_positive"] = (
            primary_delta["point"] > 0.0 if panel_name == "993" else None
        )
        decision_conditions = {
            key: value for key, value in primary_conditions.items() if value is not None
        }
        primary_adjudication = {
            "status": "passed" if all(decision_conditions.values()) else "not_passed",
            "conditions": primary_conditions,
            "primary_point": primary_delta["point"],
            "primary_ci95": primary_delta["ci95"],
            "directional_point_deltas": directional_deltas,
            "real_fpr_point_deltas_by_training_source": source_fpr_deltas,
            "same_domain_macro_point_delta": same_domain_delta,
            "equal_measured_fpr_macro_point_delta": equal_fpr_delta,
            "recalibrated_5_percent_macro_point_delta": recalibrated_delta,
            "net_held_cross_domain_transitions_by_training_source": net_held_recovered,
            "net_cross_domain_denominator": n * len(SEEDS) * len(SOURCES),
            "net_real_false_positive_transitions_by_training_source": net_false_positives,
            "real_false_positive_denominator_per_training_source": n * len(SEEDS),
        }
        attribution_gates = {}
        for control in ("S", "T", "I", "U"):
            direction_records = {
                source: panel_summary[
                    f"attribution/N-minus-{control}/i1d1/{source}/fixed5/held"
                ]
                for source in SOURCES
            }
            attribution_gates[f"N_minus_{control}"] = {
                "status": (
                    "passed"
                    if all(
                        record["point"] > 0.0 and record["ci95"][0] > 0.0
                        for record in direction_records.values()
                    )
                    else "not_passed"
                ),
                "by_direction": direction_records,
                "interpretation_allowed": all(decision_conditions.values()),
            }
        discrete_records = {
            source: panel_summary[
                f"discrete_increment/N-O/{source}/fixed5/held"
            ]
            for source in SOURCES
        }
        attribution_gates["discrete_increment"] = {
            "status": (
                "passed"
                if all(
                    record["point"] > 0.0 and record["ci95"][0] > 0.0
                    for record in discrete_records.values()
                )
                else "not_passed"
            ),
            "by_direction": discrete_records,
            "interpretation_allowed": all(decision_conditions.values()),
        }

        panels[panel_name] = {
            "ancestors": n,
            "summary": panel_summary,
            "by_seed": panel_seed_rows,
            "seed_101_vs_remaining": grouped_seed_contributions,
            "bootstrap_draws": draws,
            "bootstrap_seed": config["bootstrap"]["seed"],
            "primary_adjudication": primary_adjudication,
            "attribution_gates": attribution_gates,
            "primary_point": primary_delta["point"],
        }

    sensitivity_positive = panels["993"]["primary_point"] > 0.0
    main_adjudication = panels["989"]["primary_adjudication"]
    main_adjudication["conditions"]["sensitivity_993_point_positive"] = sensitivity_positive
    main_adjudication["status"] = (
        "passed" if all(main_adjudication["conditions"].values()) else "not_passed"
    )
    main_adjudication["sensitivity_993_primary_point"] = panels["993"]["primary_point"]
    for gate in panels["989"]["attribution_gates"].values():
        gate["interpretation_allowed"] = main_adjudication["status"] == "passed"

    result = {
        "status": "analysis_complete",
        "analysis_code_sha": args.code_sha,
        "configuration_sha256": sha(root / "config.json"),
        "input_admission_sha256": sha(root / "input-admission.json"),
        "fit_seal_sha256": sha(fit_path),
        "cells": 56,
        "versions": ["O", "N", "S", "T", "U", "I"],
        "panels": panels,
        "elapsed_cpu_seconds": time.perf_counter() - started,
    }
    output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({
        "status": "passed",
        "analysis_sha256": sha(output),
        "elapsed_cpu_seconds": result["elapsed_cpu_seconds"],
        "panels": {
            key: {
                "ancestors": value["ancestors"],
                "summary_cells": len(value["summary"]),
                "by_seed_cells": len(value["by_seed"]),
            } for key, value in panels.items()
        },
    }, sort_keys=True))


if __name__ == "__main__":
    main()
