"""Reconcile the two archived B receipts offline and print operating points as CSV."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
METRICS = ("actual_fpr", "seen_recall", "unseen_recall", "equal_fpr_unseen_recall", "unseen_auroc")
MATCHED = {"Zk_point": "matched_arm_Zk_point", "Zk_pair_true": "matched_arm_Zk_pair",
           "Zk_pairing_interaction": "matched_arm_Zk_pairing_interaction"}


def checked(name, digest):
    # Windows checkouts may add CR at every line break.
    data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: archived SHA-256 mismatch")
    return json.loads(data)


def check(main, other, key):
    if main != other:
        raise ValueError(f"{key}: {main} != {other}")


def reconcile():
    run = checked("result.json", "104439a46dee5fedb0c6b608acc6cd05a12e45fa9fdcac7811806661a7c4f431")
    verify = checked("verify.json", "ed2a8557c39e5b8237e482ab04115e0fa50c75f4366cfb76e59de7005078ec07")
    prov, ev, joins = run["provenance"], run["evaluation"], verify["input_checks"]
    checked("config.json", prov["config_sha256"])
    check(prov["config_sha256"], verify["config_sha256"], "config")
    check(prov["predictions_sha256"], verify["sources_sha256"]["predictions"], "predictions")
    check(verify["status"], "pass", "independent computation")
    check(verify["predictions"]["decision_disagreements"], 0, "disagreements")
    for name, field in (("training", "train"), ("panel", "ordered_dev"), ("calibration", "calibration")):
        check(prov["joins"][name], joins[field + "_rows_sha256"], name)
    for direction, rank in run["ranks"].items():
        spectra = verify["spectra"]
        check(rank["k"], spectra["k"][direction], "common rank")
        check(rank["k_sensitivity"], spectra["k_2tau"][direction], "common rank at 2*tau")
        check(rank["rank_A"], spectra["A56"][direction]["ranks"][0], "rank A")
        for cell, expected in rank["rank_Z"].items():
            seed, arm = cell.split("-")
            check(expected, spectra["Z256"][f"{seed}-{direction}-{arm}-D"]["ranks"][0], cell)

    gaps = []

    def compare(record, reference):
        for metric in METRICS:
            key = "fpr" if metric == "actual_fpr" else metric
            gaps.append(abs(record["primary"][metric] - reference[key]))
        gaps.append(abs(record["nested_993"]["unseen_recall"] - reference["nested_993_unseen_recall"]))

    for key, ref in verify["points_989"].items():
        arm, direction, method = key.split("__")
        compare(ev["methods"][arm][direction][method], ref)
    for arm, contrasts in verify["contrasts"].items():
        for key, ref in contrasts.items():
            comp = ev["comparisons"][arm][MATCHED.get(key, key)]
            for scope in ("H", "W", "macro"):
                target = ref["macro"] if scope == "macro" else ref["direction"][scope]
                compare(comp[scope], target)
                boot = comp[scope]["bootstrap"]
                ci = boot["fixed_threshold"]["unseen_recall"]["ci"]
                gaps.extend(abs(a - b) for a, b in zip(ci, target["fixed_unseen_ci"], strict=True))
                if "resampled_calibration" in ref:
                    cal = ref["resampled_calibration"]
                    expected = cal if scope == "macro" else cal["direction"][scope]
                    observed = boot["resampled_calibration"]["unseen_recall"]
                    gaps.append(abs(observed["bootstrap_mean"] - expected["draw_mean"]))
                    gaps.extend(abs(a - b) for a, b in zip(observed["ci"], expected["ci"], strict=True))
    if not all(g <= 1e-12 for g in gaps):
        raise ValueError(f"Disagreement between receipts: {max(gaps)}")
    check(ev["decisions"]["deployment"]["pass"], verify["stops"]["deployment_pass"], "deployment")
    for arm in ("i1d1", "i1d0"):
        for key in ("representation_pair", "ancestor_pairing"):
            check(ev["decisions"][key][arm]["pass"], verify["stops"][key][arm]["pass"], (key, arm))
        check(ev["decisions"]["interaction"][arm]["pass"], verify["stops"]["interaction_signal"][arm], arm)
    check(ev["decisions"]["scientific_advancement"]["pass"], verify["stops"]["scientific_advancement"], "science")
    print(f"Matched {len(gaps)} values; maximum gap {max(gaps):.3g}.", file=sys.stderr)
    return ev["methods"]


def report(methods, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["arm", "train", "method", *(f"{m}_pct" for m in METRICS),
                     "nested_993_unseen_recall_pct", "denominator_per_role", "false_positives_added",
                     "false_positives_removed", "unseen_misses_recovered", "unseen_misses_added"])
    for arm, scopes in methods.items():
        for scope in ("macro", "H", "W"):
            for method, rec in sorted(scopes[scope].items()):
                exchange = rec["exchange_vs_O"]
                writer.writerow([arm, scope, method, *(f"{100 * rec['primary'][m]:.6f}" for m in METRICS),
                                 f"{100 * rec['nested_993']['unseen_recall']:.6f}",
                                 *(exchange[m] for m in ("denominator_per_role", "false_positives_added",
                                                         "false_positives_removed", "unseen_misses_recovered",
                                                         "unseen_misses_added"))])


if __name__ == "__main__":
    report(reconcile(), sys.stdout)
