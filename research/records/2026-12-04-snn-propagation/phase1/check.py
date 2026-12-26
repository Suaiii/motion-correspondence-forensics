"""Replay the Phase 1 accounting from compact tables, without media or training.

Default: pinned pre-merge snapshots. With --merged: current files at those paths.
Rate columns in the output are percentages, differences are percentage points.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import subprocess


ROOT = Path(__file__).resolve().parents[4]
R = "research/records/2026-12-04-snn-propagation/"
A, B = R + "mechanism-a/", R + "optimization-b/"
E = "research/records/2026-12-20-transfer/"
OLD = "research/records/R-016-snn-robustness-plan-20261127/"
REFS = dict(main="ec3c32ad50fa264d7f1bcc0547948d22bfe6acab",
            a="91d797b16a7103b91ccb4355f91ff6786e1cebd2",
            b="a487a1f8b41763b93e67a974e571cfc97e9fa80b",
            e="a70264e3a0e5d90215fcd6d7b43150f55796bfc6")
inputs = {}


def load(path, ref="main"):
    data = ((ROOT / path).read_bytes() if merged else subprocess.check_output(
        ["git", "show", REFS[ref] + ":" + path], cwd=ROOT))
    inputs[path] = {"ref": ref, "sha256": hashlib.sha256(data).hexdigest()}
    if path.endswith(".json"):
        return json.loads(data)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    inputs[path]["rows"] = len(rows)
    return rows


def select(rows, n, **filters):
    subset = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    if len(subset) != n:
        raise ValueError((filters, len(subset), n))
    return subset


def avg(rows, key):
    return 100 * mean(float(r[key]) for r in rows)


def check(x, y, label, tolerance=1e-10):
    if not abs(float(x) - float(y)) <= tolerance:
        raise ValueError((label, x, y))


def early():
    fusion = load(OLD + "P08_FUSION_AUDIT_20261212.json")
    f = {name: 100 * mean(r[name]["macro"] for r in fusion.values()) for name in fusion["17"]}
    night = R + "overnight-final-exports/"
    training = load(night + "training.csv")
    long = {arm: {step: avg(select(training, 14, arm=arm, step=step, target_fpr="0.05"),
                            "auroc_macro") for step in ("918", "3060")} for arm in ("i1d1", "i1d0")}
    micro = load(night + "microdose_by_seed.csv")
    change = {k: avg(select(micro, 14, dose="phase_0.125", step="3060", target_fpr="0.05",
                            arm="snn_minus_continuous", metric=k), "rate")
              for k in ("flip", "harm", "correction", "net")}
    check(change["harm"] - change["correction"], change["net"], "net errors")
    return {"P08_macro_auc": f, "historical_1000_auc": long, "micro_200_delta": change}


def dual(panel):
    metrics = load(R + "joint-ab/result.json")["panels"][panel]["metrics"]
    b1 = load(B + "B1_PANELS_" + panel + "_PER_SEED.csv")
    b3 = load(R + "joint-ab/B3_CONTROL_AUDIT_20261213.json")["means"]
    result = {}
    for arm in ("i1d1", "i1d0"):
        heads = {}
        for head in "OGSC":
            rows = select(b1, 14, arm=arm, head=head)
            heads[head] = {k: avg(rows, c) for k, c in
                           (("auc", "auroc_macro"), ("recall5", "macro_recall_0.05"),
                            ("fpr5", "fpr_0.05"))}
        for k, value in heads["O"].items():
            check(value, 100 * metrics[k][arm]["point"], (panel, arm, k))
        result[arm] = {"heads": heads,
                       "integration_auc_pp": heads["O"]["auc"] - 100 * metrics["auc"]["i0"+arm[2:]]["point"],
                       "coverage_484_minus_399_pp": {
                           k: 100 * (b3[f"{panel}/{arm}/484"][k] - b3[f"{panel}/{arm}/399"][k])
                           for k in ("auroc:macro", "0.05:fixed:fpr", "0.05:fixed:macro", "matched5:macro")}}
    result["interaction_pp"] = result["i1d1"]["integration_auc_pp"] - result["i1d0"]["integration_auc_pp"]
    return result


FIELDS = ("fpr", "seen", "held", "equal_seen", "equal_held")


def compare_anchors(panel):
    """Join by direction of training, never by row position or held generator."""
    models = select(load(B + "B4_" + panel + "_PER_SEED.csv"), 14*16*16, family="cells")
    base = {(r["condition"], r["seed"], r["metric"]): float(r["value"]) for r in models}
    check(len(base), len(models), "unique B4 cell keys")
    rows = select(load(A + "AR4_BY_SEED_20261217.csv"), 56, panel=panel)
    anchor = {}
    for r in rows:
        src, arm, seed = r["training_source"], r["arm"], r["seed"]
        seen, held = ("hunyuan", "wan") if src == "H" else ("wan", "hunyuan")
        values = {}
        for model in ("D", "M"):
            cond = f"{src}|{arm}|{model}|original"
            values[model] = [base[cond, seed, "0.05|" + x] for x in
                             ("fixed|real", "fixed|"+seen, "fixed|"+held,
                              "matched|"+seen, "matched|"+held)]
        for v, name in zip(values["D"], ("real", "seen", "held", "eq_seen", "eq_held")):
            key = "O_equal5/" + name[3:] if name.startswith("eq_") else "O_fixed5/" + name
            check(v, r[key], ("AR4", panel, src, arm, seed, key))
        anchor[seed, src, arm] = values["D"]
        r["M_delta"] = values["M"][2] - values["D"][2]
        r["N_delta"] = float(r["N_fixed5/held"]) - values["D"][2]
    check(len(anchor), 56, "distinct anchors")
    report = {}
    for arm in ("i1d1", "i1d0"):
        group = select(rows, 28, arm=arm)
        report[arm] = {k: avg(group, k) for k in ("M_delta", "N_delta")}
        for i, key in enumerate(FIELDS):
            report[arm][key] = 100 * mean(v[i] for (_, _, a), v in anchor.items() if a == arm)
    report["N_interaction_pp"] = report["i1d1"]["N_delta"] - report["i1d0"]["N_delta"]
    return anchor, report


def recent(panel, anchor):
    ar_cols = ("0.05|fixed|fpr", "0.05|fixed|seen", "0.05|fixed|held", "equal5|seen", "equal5|held")
    b_cols = ("0.05:fixed:fpr", "0.05:fixed:seen", "0.05:fixed:held", "matched5:seen", "matched5:held")
    tables = [
        ("A5", A+"AR5_ENDPOINTS_20261222.csv", "a", "D", "train",
         ("fpr", "seen", "held", "equal5_seen", "equal5_held"), ["aligned"]),
        ("A6", A+"ar6/frozen_endpoints.csv", "a", "T0", "source", ar_cols, ["T2"]),
        ("A7", A+"ar7/endpoints.csv", "a", "T0", "source", ar_cols, ["N", "F", "Nlate"]),
        ("B10", B+"B10_ENDPOINTS.csv", "b", "D", "source", b_cols, ["hard", "random"]),
    ]
    result = {}
    for name, path, branch, orig, source, cols, methods in tables:
        rows = [r for r in load(path, branch) if r["panel"] == panel and r.get("target_fpr", "0.05") == "0.05"]
        for method in [orig] + methods:
            data = {}
            for r in select(rows, 12, method=method):
                key = r["seed"], r[source], r["arm"]
                data[key] = [float(r[col]) for col in cols]
                if method == orig:
                    for col, v, old in zip(cols, data[key], anchor[key]):
                        check(v, old, (name, key, col))
            if set(data) != {k for k in anchor if k[0] in ("101", "103", "107")}:
                raise ValueError((name, method, "missing cells"))
            if method == orig and name != "A5":
                continue
            # Raw anchor rates once. Otherwise the intervention minus anchor; A7 reverses sign.
            for arm in ("i1d1", "i1d0"):
                group = [k for k in data if k[2] == arm]
                def difference(k, i):
                    if method == orig:
                        return data[k][i]
                    return (data[k][i] - anchor[k][i]) * (-1 if name == "A7" else 1)
                def summary(keys):
                    return {field: 100*mean(difference(k, i) for k in keys) for i, field in enumerate(FIELDS)}
                label = ("baseline" if method == orig else
                         ("T0-"+method if name == "A7" else method+"-"+orig))
                line = {"all": summary(group)}
                if method in ("aligned", "hard", "random", "N"):
                    for src in ("H", "W"):
                        line[src] = summary([k for k in group if k[1] == src])
                    line["omit103"] = summary([k for k in group if k[0] != "103"])
                    line["equal_held_per_seed"] = {s: summary([k for k in group if k[0] == s])["equal_held"]
                                                   for s in ("101", "103", "107")}
                result[label + "/" + arm] = line
    contrasts = load(B + "B10_PAIRED.csv", "b")
    for arm in ("i1d1", "i1d0", "interaction"):
        for source in ("H", "W", "macro"):
            key = "all" if source == "macro" else source
            for cmp in ("hard-D", "random-D", "hard-random"):
                row, = select(contrasts, 1, panel=panel, contrast=cmp, source=source,
                              arm=arm, metric="matched5:held")
                def delta(a):
                    def gain(m):
                        return result[m + "-D/" + a][key]["equal_held"] if m != "D" else 0
                    x, y = cmp.split("-")
                    return gain(x) - gain(y)
                check(delta(arm) if arm != "interaction" else delta("i1d1") - delta("i1d0"),
                      100 * float(row["mean"]), (panel, arm, source, cmp))
                if arm == "interaction":
                    result.setdefault("B_interactions_equal5", {}).setdefault(cmp, {})[source] = [
                        float(row[k])*100 for k in ("mean", "ci_low", "ci_high")]
    return result


def reviews(reference):
    points = load(E + "OPERATING_POINTS_20261221.csv", "e")
    heads = load("research/records/2026-12-21-transfer-controls/operating_points.csv")
    for arm in ("i1d1", "i1d0"):
        row, = select(points, 1, architecture=arm, method="original", view="original",
                      train_to_unseen="macro")
        for k in ("fpr", "seen", "held", "equal_held"):
            check(row[("equal5_held" if k == "equal_held" else k) + "_pct"],
                  reference[arm][k], ("Dec21", arm, k), 1e-6)
    out = {}
    for r in select(heads, 44, arm="i1d1", train="macro"):
        change = 100 * (int(r["unseen_misses_recovered"]) - int(r["unseen_misses_added"])) / int(r["denominator_per_role"])
        check(change + reference["i1d1"]["held"], r["unseen_recall_pct"], r["method"], 1e-6)
        if r["method"] in ("O", "Ak_pair_true", "A56_event_lag_pair_ridge", "Zk_pair_true"):
            out[r["method"]] = float(r["unseen_recall_pct"])
    return out


def b11():
    data = load(R + "joint-ab/ar7-b11/AUDIT_20261224.json")["b"]
    counts = load(B + "B11_COUNTS.csv", "b")
    for model in data["by_model"]:
        hard, = select(counts, 1, endpoint=model, method="hard_B9")
        matched, = select(counts, 1, endpoint=model, method="M_target")
        for k in ("unique", "maximum", "selected", "count_hhi", "count_top10"):
            check(hard[k], matched[k], (model, k))
        check(hard["selected"], 1224, model)
    models = [r for name, r in data["by_model"].items() if name.endswith("i1d1")]
    check(len(models), 6, "SNN endpoints")
    return {"min_hard_to_M_snn": min(r["min_hard_to_M"] for r in models),
            "G_mass_on_hard_ids_pct": avg(models, "G_mass_on_hard_B9_ids"),
            "cosine": mean(r["static_hard_rank_G_cos"] for r in models)}


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return round(item, 7) if isinstance(item, float) else item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", action="store_true", help="use local tables instead of git snapshots")
    merged = parser.parse_args().merged
    report = {"refs": REFS, "early": early(), "B11": b11()}
    for panel in ("989", "993"):
        anchor, reference = compare_anchors(panel)
        report[panel] = {"dual": dual(panel), "B4_AR4": reference, "recent": recent(panel, anchor)}
        if panel == "989":
            report["dec21_unseen"] = reviews(reference)
    print(json.dumps(rounded(dict(report, inputs=inputs)), indent=2, sort_keys=True, allow_nan=False))
