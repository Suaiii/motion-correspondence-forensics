"""Print compact A-R5 tables from the sealed, aggregate-only v2 analysis."""

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys


ANALYSIS_SHA = "164ae1afbb90b8897ea1e8f5e3495af82577572d09cc526615eac53636116e4b"
SEEDS = (101, 103, 107)
ARMS = ("i1d1", "i1d0")
DIRECTIONS = {"H": "W", "W": "H"}
ROLES = ("fpr", "seen", "held")
NAMES = {"fpr": ("new_fp", "corrected_fp"),
         "seen": ("seen_recovered", "seen_new_fn"),
         "held": ("held_recovered", "held_new_fn")}


def cells(results):
    for panel in ("989", "993"):
        table = results["panels"][panel]
        for seed, direction, arm in product(SEEDS, DIRECTIONS, ARMS):
            key = f"{seed}-{direction}-{arm}"
            ids = dict(panel=int(panel), seed=seed, train=direction, held_out=DIRECTIONS[direction], arm=arm)
            yield ids, table["points"], table["transitions"][key + "|aligned-D"], key


def endpoints(results):
    """Transitions use each model's own calibration cutoff against its paired D."""
    for ids, points, changes, key in cells(results):
        for method, alpha in product(("D", "aligned"), ("0.05", "0.01")):
            here = points[key + "-" + method]
            row = dict(**ids, method=method, target_fpr=alpha, **here[alpha])
            for kind in ROLES:
                rate = here[f"{alpha}|fixed|{kind}"]
                row[kind] = rate
                row[kind + "_count"] = round(rate * ids["panel"])
                if method == "aligned":
                    left, right = NAMES[kind]
                    row[left] = changes["counts"][f"{alpha}|{kind}|gains"]
                    row[right] = changes["counts"][f"{alpha}|{kind}|losses"]
                else:
                    row.update(dict.fromkeys(NAMES[kind], ""))
            for kind in ("seen", "held"):
                row["equal5_" + kind] = here[f"equal5|{kind}"]
                row["auroc_" + kind] = here[f"auroc|{kind}"]
            yield row


def motion(results):
    for ids, _, changes, _ in cells(results):
        for metric, limits in results["motion_boundaries"].items():
            for j, tier in enumerate(("low", "middle", "high")):
                row = dict(**ids, metric=metric, tier=tier, lower_exclusive=limits[j-1] if j else "",
                           upper_inclusive=limits[j] if j < 2 else "")
                for kind in ROLES:
                    for alpha in ("0.05", "0.01"):
                        for name, label in zip(NAMES[kind], ("gains", "losses")):
                            part = changes["motion"][f"{alpha}|{kind}|{label}|{metric}"][j]
                            row[kind + "_n"] = part["n"]
                            row[name + ("_5" if alpha == "0.05" else "_1")] = part["change"]
                yield row


def contrasts(results):
    for panel in ("989", "993"):
        data = results["panels"][panel]["contrasts"]["aligned-D"]
        for direction, arm in product((*DIRECTIONS, "macro"), (*ARMS, "discrete_excess")):
            key = f"{direction}|{arm}"
            for source, family in ((data, "metric"), (data["transitions"], "exchange")):
                for metric, stats in source[key].items():
                    yield dict(panel=int(panel), train=direction, arm=arm, family=family,
                               metric=metric, point=stats["point"],
                               lo95=stats["ci95"][0], hi95=stats["ci95"][1],
                               **{"seed_" + str(s): v for s, v in zip(SEEDS, stats["per_seed"])})


TABLES = {"endpoints": endpoints, "motion": motion, "contrasts": contrasts}


def emit(analysis, table, stream):
    if hashlib.sha256(analysis).hexdigest() != ANALYSIS_SHA:
        raise ValueError("Expected sealed A-R5 v2 aligned-analysis.json")
    rows = list(TABLES[table](json.loads(analysis)))
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("table", choices=TABLES)
    args = parser.parse_args()
    emit(args.analysis.read_bytes(), args.table, sys.stdout)
