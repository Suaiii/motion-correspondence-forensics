"""Evaluate frozen clean-calibration thresholds on verified same-clip score pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import audit_rows


def evaluate(rows, clean, draws, seed):
    audit_rows(rows, evaluation_only=True)
    calibration = [r for r in rows if r["split"] == "calibration"]
    if any(r["label"] != 0 or r["condition"] != clean for r in calibration):
        raise ValueError("calibration must contain only clean real clips")
    if len({r["ancestor_id"] for r in calibration}) != len(calibration):
        raise ValueError("calibration needs one clip per ancestor")
    cal = np.sort(np.array([r["logit"] for r in calibration], dtype=float))
    if not np.isfinite(cal).all():
        raise ValueError("calibration scores must be finite")
    # A nonzero empirical estimate at the 1% target needs 100 calibration clips.
    if len(cal) < 100:
        raise ValueError("1% resolution requires at least 100 calibration ancestors")
    by_condition = {}
    identity_fields = ("ancestor_id", "label", "real_source", "generator")
    for row in rows:
        if row["split"] != "development_test":
            continue
        by_condition.setdefault(row["condition"], {})[row["sample_id"]] = (
            tuple(row[key] for key in identity_fields), row["logit"])
    if clean not in by_condition or len(by_condition) < 2:
        raise ValueError("expected clean evaluation and at least one processed condition")
    baseline = by_condition.pop(clean)
    keys = sorted(baseline)
    identities = [baseline[k][0] for k in keys]
    originals = np.array([baseline[k][1] for k in keys], dtype=float)
    _, group = np.unique([r[0] for r in identities], return_inverse=True)
    labels = np.array([r[1] for r in identities])
    if set(labels) != {0, 1}:
        raise ValueError("expected both evaluation classes")
    n = int(group.max()) + 1
    rng = np.random.default_rng(seed)
    sample_weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    classes = {"real": labels == 0, "generated": labels == 1}
    subgroup_fields = ((2, classes["real"]), (3, classes["generated"]))

    def group_sum(values):
        totals = np.zeros(n)
        np.add.at(totals, group, values)
        return totals

    def paired_summary(mask, values):
        total = sample_weights @ group_sum(mask)
        nonempty = total > 0
        if not nonempty.any():
            raise ValueError("subgroup absent from all bootstrap draws")
        sums = sample_weights[nonempty] @ group_sum(np.where(mask, values, 0))
        return dict(delta=float(values[mask].mean()),
                    paired_95_interval=np.quantile(sums / total[nonempty], [.025, .975]).tolist(),
                    draws=int(nonempty.sum()))

    controls = {}
    recipes = {}
    thresholds = {f"{alpha:.0%}": float(cal[int(np.ceil((1 - alpha) * len(cal))) - 1])
                  for alpha in (.01, .05)}
    for label, mask in classes.items():
        controls[label] = dict(clips=int(mask.sum()), ancestors=len(np.unique(group[mask])))
    for condition, members in sorted(by_condition.items()):
        if set(members) != set(keys) or any(members[k][0] != baseline[k][0] for k in keys):
            raise ValueError(f"sample identity or pair membership differs for {condition}")
        processed = np.array([members[k][1] for k in keys], dtype=float)
        if not np.isfinite(originals).all() or not np.isfinite(processed).all():
            raise ValueError("evaluation scores must be finite")
        drift = processed - originals
        output = dict(score_drift={name: paired_summary(mask, drift) for name, mask in classes.items()},
                      working_points={})
        for name, cut in thresholds.items():
            before = (originals > cut).astype(int)
            after = (processed > cut).astype(int)
            summary = {}
            for label, selected in classes.items():
                summary[label] = dict(clean_hits=int(before[selected].sum()),
                                      clean_rate=float(before[selected].mean()),
                                      processed_hits=int(after[selected].sum()),
                                      processed_rate=float(after[selected].mean()),
                                      **paired_summary(selected, after - before))
            point = dict(real_only=dict(fpr=summary["real"]["processed_rate"],
                                        recall=summary["generated"]["clean_rate"]),
                         generated_only=dict(fpr=summary["real"]["clean_rate"],
                                             recall=summary["generated"]["processed_rate"]),
                         both=dict(fpr=summary["real"]["processed_rate"],
                                   recall=summary["generated"]["processed_rate"]),
                         paired=summary, by_real_source={}, by_generator={})
            for out_key, (field, cls) in zip(("by_real_source", "by_generator"), subgroup_fields):
                for subgroup in sorted({r[field] for r, include in zip(identities, cls) if include}):
                    mask = cls & np.array([r[field] == subgroup for r in identities])
                    point[out_key][subgroup] = dict(n=int(mask.sum()),
                                                    clean_rate=float(before[mask].mean()),
                                                    processed_rate=float(after[mask].mean()))
            output["working_points"][name] = point
        recipes[condition] = output
    return dict(calibration_ancestors=len(cal), evaluation_ancestors=n,
                evaluation_counts=controls, thresholds=thresholds, bootstrap_seed=seed,
                bootstrap_draws=draws, conditions=recipes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clean", default="original")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=69017)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    with args.predictions.open("rb") as source:
        prediction_hash = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        rows = [json.loads(line) for line in source]
    result = evaluate(rows, args.clean, args.bootstrap, args.seed)
    result["predictions_sha256"] = prediction_hash
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
