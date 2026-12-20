"""Export compact A-R2 operating-point and per-seed identity tables."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


SOURCES = ("H", "W")
ARMS = ("i1d1", "i1d0")
VIEWS = ("original", "crf23", "crf32")
ROLES = ("real", "HunyuanVideo", "Wan2.1")
WORKPOINTS = ("fixed0.05", "recal0.05", "fixed0.01", "recal0.01", "equal5")
TRANSITIONS = (
    "new_error",
    "corrected",
    "persistent_error",
    "persistent_correct",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(source, panel, name):
    try:
        return panel["absolute"][name]
    except KeyError as exc:
        raise ValueError(f"Missing registered absolute metric: {source}: {name}") from exc


def reconstructed_count(values, panel_size, name):
    total = 0
    for rate in values:
        if rate is None:
            continue
        exact = rate * panel_size
        count = round(exact)
        if abs(exact - count) > 1e-7:
            raise ValueError(f"Noninteger per-seed count for {name}: {exact}")
        total += count
    return total


def operating_rows(results):
    rows = []
    seeds = results["seeds"]
    for panel_name in ("989", "993"):
        panel_size = int(panel_name)
        panel = results["panels"][panel_name]
        denominator = panel_size * len(seeds)
        for source in SOURCES:
            for arm in ARMS:
                for view in VIEWS:
                    for role in ROLES:
                        auc_key = f"{source}/{arm}/auroc/{view}/{role}"
                        auc = panel["absolute"].get(auc_key)
                        for workpoint in WORKPOINTS:
                            name = f"{source}/{arm}/{workpoint}/{view}/{role}"
                            rate = metric(source, panel, name)
                            row = {
                                "panel": panel_name,
                                "train_source": source,
                                "arm": arm,
                                "view": view,
                                "role": role,
                                "workpoint": workpoint,
                                "rate_point": rate["point"],
                                "rate_ci95": json.dumps(rate["ci95"], separators=(",", ":")),
                                "auroc_point": auc["point"] if auc else None,
                                "auroc_ci95": json.dumps(auc["ci95"], separators=(",", ":")) if auc else None,
                                "denominator": denominator,
                                "transition_denominator": None,
                                "conditional_lost_hit_point": None,
                                "conditional_lost_hit_ci95": None,
                                "conditional_lost_hit_numerator": None,
                                "conditional_eligible_denominator": None,
                                "conditional_lost_hit_count_ratio": None,
                            }
                            for key in (*TRANSITIONS, "clean_hits", "loss_given_clean_hit"):
                                row[f"{key}_point"] = None
                                row[f"{key}_ci95"] = None

                            if view != "original" and workpoint != "equal5":
                                row["transition_denominator"] = denominator
                                transition_values = {}
                                for key in (*TRANSITIONS, "clean_hits", "loss_given_clean_hit"):
                                    value = metric(source, panel, f"{name}/{key}")
                                    row[f"{key}_point"] = value["point"]
                                    row[f"{key}_ci95"] = json.dumps(
                                        value["ci95"], separators=(",", ":")
                                    )
                                    transition_values[key] = value

                                counts = {
                                    key: reconstructed_count(
                                        transition_values[key]["by_seed"],
                                        panel_size,
                                        f"{name}/{key}",
                                    )
                                    for key in (*TRANSITIONS, "clean_hits")
                                }
                                if sum(counts[key] for key in TRANSITIONS) != denominator:
                                    raise ValueError(
                                        f"Four transition classes do not partition {name}: "
                                        f"{counts}, denominator={denominator}"
                                    )
                                for key, value in counts.items():
                                    row[f"{key}_count"] = value

                                row["conditional_lost_hit_point"] = transition_values[
                                    "loss_given_clean_hit"
                                ]["point"]
                                row["conditional_lost_hit_ci95"] = json.dumps(
                                    transition_values["loss_given_clean_hit"]["ci95"],
                                    separators=(",", ":"),
                                )
                                row["conditional_lost_hit_numerator"] = counts["new_error"]
                                row["conditional_eligible_denominator"] = counts["clean_hits"]
                                row["conditional_lost_hit_count_ratio"] = (
                                    counts["new_error"] / counts["clean_hits"]
                                    if counts["clean_hits"]
                                    else None
                                )
                            else:
                                for key in (*TRANSITIONS, "clean_hits"):
                                    row[f"{key}_count"] = None
                            rows.append(row)
    return rows


def identity_rows(results):
    rows = []
    seeds = results["seeds"]
    for panel_name in ("989", "993"):
        interactions = results["panels"][panel_name]["interactions"]
        for seed_index, seed in enumerate(seeds):
            for arm in ARMS:
                for target in SOURCES:
                    for view in VIEWS[1:]:
                        prefix = f"fixed0.05/{view}/{arm}/{target}/"

                        def seed_value(name):
                            return interactions[prefix + name]["by_seed"][seed_index]

                        same = seed_value("L_seen")
                        cross = seed_value("L_held")
                        registered = seed_value("J")
                        clean_gap = seed_value("clean_gap")
                        encoded_gap = seed_value("encoded_gap")
                        from_losses = cross - same
                        from_migration_gap = encoded_gap - clean_gap
                        difference = max(
                            abs(registered - from_losses),
                            abs(registered - from_migration_gap),
                        )
                        if difference > 1e-12:
                            raise ValueError(
                                f"Per-seed J identity failed: {panel_name}/{seed}/"
                                f"{arm}/{target}/{view}: {difference}"
                            )
                        rows.append(
                            {
                                "panel": panel_name,
                                "seed": seed,
                                "arm": arm,
                                "target": target,
                                "view": view,
                                "L_same": same,
                                "L_cross": cross,
                                "J_registered": registered,
                                "J_from_losses": from_losses,
                                "J_from_migration_gap": from_migration_gap,
                                "max_identity_abs_diff": difference,
                            }
                        )
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--commit", default="unrecorded")
    args = parser.parse_args()

    results = json.loads(args.results.read_text())
    audit = json.loads(args.audit.read_text())
    if audit["results_sha256"] != sha(args.results):
        raise ValueError("Independent audit is bound to another primary results file")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    point_rows = operating_rows(results)
    per_seed_rows = identity_rows(results)
    point_path = args.output_dir / "operating-points.csv"
    identity_path = args.output_dir / "per-seed-identities.csv"
    write_csv(point_path, point_rows)
    write_csv(identity_path, per_seed_rows)
    receipt = {
        "export_code_commit": args.commit,
        "export_code_sha256": sha(Path(__file__).resolve()),
        "results_sha256": sha(args.results),
        "independent_audit_sha256": sha(args.audit),
        "operating_points": {
            "file": point_path.name,
            "sha256": sha(point_path),
            "rows": len(point_rows),
            "four_way_transition_rows": sum(
                row["transition_denominator"] is not None for row in point_rows
            ),
        },
        "per_seed_identities": {
            "file": identity_path.name,
            "sha256": sha(identity_path),
            "rows": len(per_seed_rows),
            "maximum_absolute_identity_difference": max(
                row["max_identity_abs_diff"] for row in per_seed_rows
            ),
        },
    }
    receipt_path = args.output_dir / "export-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
