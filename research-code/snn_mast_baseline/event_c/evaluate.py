#!/usr/bin/env python3
"""Sealed CPU evaluation for the 2026-12-25 exposed development experiment."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import platform
import sys
import uuid

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
import numpy as np

from contract import (CONFIG, GROUPS, HELD, REAL, check_seal, disk, fit, original,
                      read_cache, read_endpoint, require, score, sha)
from bootstrap import paired_bootstrap
from metrics import (auc, confusion_counts, equal_fpr_recall, paired_contrasts,
                     paired_transition, percentile_interval, rates_for_groups,
                     rescue_counts, threshold)

ALL_ARMS = tuple(dict.fromkeys([*CONFIG["arms"], *CONFIG.get("optional", [])]))
ALL_VIEWS = ("clean", "crf32", "scale320", "scale480")


def json_dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def load_manifest(project):
    path = project / CONFIG["source_manifest"]
    expected = original(path)
    return expected, path


def load_view(data_dir, view, n3, clean_rows=None):
    rows, features, seal = read_cache(data_dir, view, n3, clean_rows)
    ids = list(rows)
    require(features["semantic"].shape == (len(ids), 512), f"{view}: semantic dimension")
    require(features["statistics"].shape == (len(ids), 112), f"{view}: statistics dimension")
    return {"rows": rows, "ids": ids, "features": features, "seal": seal}


def ref_cache_path(run_dir):
    return run_dir / "eval" / "refs" / "refs.npz"


def build_references(project, run_dir, n3, manifest_path, data_dir, commit):
    clean = load_view(data_dir, "clean", n3)
    rows = clean["rows"]
    train_ids = [sid for sid, row in rows.items() if row["split"] == "train"]
    require(len(train_ids) == CONFIG["counts"]["train_real"] + CONFIG["counts"]["train_fake"],
            "reference training population")
    train_y = np.array([rows[sid]["label"] for sid in train_ids], dtype=np.float64)
    require(np.count_nonzero(train_y == 0) == CONFIG["counts"]["train_real"] and
            np.count_nonzero(train_y == 1) == CONFIG["counts"]["train_fake"],
            "reference train class counts")
    ids = clean["ids"]
    id_pos = {sid: i for i, sid in enumerate(ids)}
    output = {}
    diagnostics = {}
    models = {}
    for name in ("semantic", "statistics"):
        x = clean["features"][name]
        model, diagnostic = fit(x[[id_pos[sid] for sid in train_ids]], train_y)
        values = score(x, model)
        output[name] = values
        diagnostics[name] = diagnostic
        models[name] = {"mean": model[0].tolist(), "scale": model[1].tolist(), "weights_bias": model[2].tolist()}
    target = ref_cache_path(run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, sample_id=np.asarray(ids, dtype=np.str_),
             semantic_logit=output["semantic"].astype(np.float64),
             statistics_logit=output["statistics"].astype(np.float64))
    ref_meta = {
        "verified": True, "type": "exposed_development_reference", "clean_sha256": clean["seal"]["sha256"],
        "manifest_sha256": sha(manifest_path), "fit": diagnostics, "model": models,
        "n": len(ids), "sha256": sha(target), "commit": commit,
        "numpy": np.__version__, "python": platform.python_version(),
    }
    json_dump(target.with_suffix(".json"), ref_meta)
    return clean, output, ref_meta


def load_references(run_dir, clean, commit):
    target = ref_cache_path(run_dir)
    meta_path = target.with_suffix(".json")
    require(target.is_file() and meta_path.is_file(), "references are absent; run refs first")
    meta = json.loads(meta_path.read_bytes())
    check_seal(target, meta)
    # The original evaluator and independently fitted, autograd-checked references
    # have separate immutable releases. Validate the producer, not a later reader.
    if meta.get("commit") != commit:
        expected = {
            "commit": "123c7c8293ba9c21ecc27001c05d5bbd0130b8ef",
            "sha256": "b4bc713ca5beba13f15debffb9948a2a1a6b1f964099671144a4ed7f9c456caa",
            "contract_sha256": sha(Path(__file__).with_name('contract.py')),
            "config_sha256": sha(Path(__file__).resolve().parents[3] /
                "research/records/2026-12-25-snn-event-coding/c/config.json"),
            "manifest_sha256": CONFIG["source_sha256"]
        }
        require(all(meta.get(k)==v for k,v in expected.items()), "unverified reference producer")
    require(meta["clean_sha256"] == clean["seal"]["sha256"] and meta["n"] == len(clean["ids"]),
            "references belong to another clean cache")
    with np.load(target, allow_pickle=False) as pack:
        ids, sem, stats = pack["sample_id"], pack["semantic_logit"], pack["statistics_logit"]
    require(ids.dtype.kind == "U" and sem.shape == stats.shape == ids.shape and
            set(ids.tolist()) == set(clean["ids"]) and np.isfinite(sem).all() and np.isfinite(stats).all(),
            "reference score file shape/content")
    order = {sid:i for i,sid in enumerate(ids.tolist())}
    for label, recorded in (('semantic',sem),('statistics',stats)):
        replay = apply_reference_model(clean['features'][label],meta['model'][label])
        target_scores = recorded[[order[sid] for sid in clean['ids']]]
        require(np.max(np.abs(replay-target_scores))<1e-8, 'reference weight or score mismatch')
    return ({sid: float(sem[i]) for i, sid in enumerate(ids.tolist())},
            {sid: float(stats[i]) for i, sid in enumerate(ids.tolist())}, meta)


def load_endpoint(project, seed, arm, view, view_pack, clean_pack, checkpoint=None):
    rows = view_pack["rows"]
    expected_ids = [sid for sid in view_pack["ids"]
                    if rows[sid]["split"] in (("calibration", "development_test") if view == "clean"
                                               else ("development_test",))]
    seals = {"clean": clean_pack["seal"], view: view_pack["seal"]}
    folder = project / CONFIG["run"] / "train" / f"seed{seed}" / arm
    values, meta = read_endpoint(folder, seed, arm, view, expected_ids, seals,
                                 checkpoint=checkpoint)
    # A must use the identical weights for the paired views.
    return {sid: float(values[i]) for i, sid in enumerate(expected_ids)}, meta


def calibration_ids(clean):
    return [sid for sid, row in clean["rows"].items() if row["split"] == "calibration" and row["label"] == 0]


def development_ids(pack):
    return [sid for sid, row in pack["rows"].items() if row["split"] == "development_test"]


def make_fusion(semantic_by_id, temporal_by_id, cal_ids):
    require(set(cal_ids) <= set(semantic_by_id) and set(cal_ids) <= set(temporal_by_id),
            "fusion missing calibration samples")
    sem_cal = np.array([semantic_by_id[sid] for sid in cal_ids], dtype=np.float64)
    temp_cal = np.array([temporal_by_id[sid] for sid in cal_ids], dtype=np.float64)
    sem_mean, sem_std = float(sem_cal.mean()), max(float(sem_cal.std()), CONFIG["references"]["std_floor"])
    temp_mean, temp_std = float(temp_cal.mean()), max(float(temp_cal.std()), CONFIG["references"]["std_floor"])
    params = {"semantic_mean": sem_mean, "semantic_std": sem_std,
              "temporal_mean": temp_mean, "temporal_std": temp_std}
    fusion = apply_fusion(semantic_by_id, temporal_by_id, params)
    fusion_cal = np.array([fusion[sid] for sid in cal_ids], dtype=np.float64)
    return fusion, {**params,
                    "threshold_5pct": threshold(fusion_cal, .05),
                    "threshold_1pct": threshold(fusion_cal, .01)}


def apply_fusion(semantic_by_id, temporal_by_id, params):
    common = set(semantic_by_id) & set(temporal_by_id)
    return {sid: .5 * ((semantic_by_id[sid] - params["semantic_mean"]) / params["semantic_std"] +
                       (temporal_by_id[sid] - params["temporal_mean"]) / params["temporal_std"])
            for sid in common}


def apply_reference_model(features, saved):
    mean = np.asarray(saved["mean"], dtype=np.float64)
    scale = np.asarray(saved["scale"], dtype=np.float64)
    w = np.asarray(saved["weights_bias"], dtype=np.float64)
    require(features.ndim == 2 and features.shape[1] == len(mean) == len(scale) and
            len(w) == len(mean) + 1, "saved reference model shape")
    return ((features - mean) / scale) @ w[:-1] + w[-1]


def subset_rows_and_scores(pack, scores, ids):
    require(set(ids) <= set(pack["rows"]) and set(ids) <= set(scores), "requested view subset missing")
    return [pack["rows"][sid] for sid in ids], np.array([scores[sid] for sid in ids], dtype=np.float64)


def aggregate_rates(logits, rows, cutoff):
    all_stats = rates_for_groups(logits, rows, cutoff, alpha=.05)
    group = all_stats["groups"]
    held_records = [group[name] for name in HELD if name in group]
    present_held = [name for name in HELD if name in group]
    held_values = [group[name]["recall"] for name in present_held]
    weak = min(present_held, key=lambda name: group[name]["recall"]) if present_held else None
    extra = {
        "fpr": all_stats["fpr"], "false_positives": all_stats["false_positives"],
        "real_n": all_stats["real_n"], "held_n_sources": len(held_records),
        "held_missing_sources": [name for name in HELD if name not in group],
        "held_macro_recall": float(np.mean(held_values)) if len(present_held) == len(HELD) else None,
        "weakest_held": weak,
        "weakest_held_recall": float(group[weak]["recall"]) if weak else None,
        "held_macro_equal_fpr_recall": (float(np.mean([x["equal_fpr_recall"] for x in held_records]))
                                        if len(present_held) == len(HELD) else None),
        "held_macro_auc": (float(np.mean([x["auc"] for x in held_records]))
                           if len(present_held) == len(HELD) else None),
        "seen_pika": group.get(CONFIG["seen"]), "mix_wildscrape": group.get(CONFIG["mix"]),
        "all_fake_source_macro_recall": all_stats["macro_recall"],
        "all_fake_source_macro_equal_fpr_recall": all_stats["macro_equal_fpr_recall"],
        "all_fake_source_macro_auc": all_stats["macro_auc"],
        "groups": group,
    }
    return extra


def check_populations(clean, changed):
    cdev = set(development_ids(clean))
    vdev = set(development_ids(changed))
    common = cdev & vdev
    require(common, f"{len(cdev)} clean development rows have no view overlap")
    # Every view row must be the exact same development identity from clean.
    for sid in vdev:
        require(clean["rows"][sid]["split"] == "development_test", f"changed sample is outside clean dev: {sid}")
    return sorted(common), sorted(cdev), sorted(vdev)


def by_id_from_ref(scores, ids):
    require(set(ids) <= set(scores), "reference lacks requested IDs")
    return {sid: scores[sid] for sid in ids}


def per_seed_view(project, data_dir, clean, views, semantic_by_view):
    """Load endpoint scores, freeze each clean calibration, and score paired views."""
    seeds, arms = CONFIG["seeds"], ALL_ARMS
    endpoint_scores = {}
    endpoint_meta = {}
    fit_meta = {}
    for seed in seeds:
        for arm in arms:
            key = (seed, arm)
            endpoint_scores[key] = {}
            endpoint_meta[key] = {}
            # Load the original endpoint first.  A paired transformed view must
            # be scored by exactly the same checkpoint when producers provide a
            # checkpoint digest.
            ordered_views = ["clean", *[v for v in views if v != "clean"]]
            checkpoint = None
            for view in ordered_views:
                pack = views[view]
                path = project / CONFIG["run"] / "train" / f"seed{seed}" / arm / f"{view}.npz"
                if not path.is_file() or not path.with_suffix(".ready.json").is_file():
                    continue
                logits, meta = load_endpoint(project, seed, arm, view, pack, clean,
                                             checkpoint=checkpoint)
                if checkpoint is None and meta.get("checkpoint_sha256") is not None:
                    checkpoint = meta["checkpoint_sha256"]
                endpoint_scores[key][view] = logits
                endpoint_meta[key][view] = meta
    for key in endpoint_scores:
        if "clean" not in endpoint_scores[key]:
            continue
        raw = endpoint_scores[key]["clean"]
        cids = calibration_ids(clean)
        cal = np.array([raw[sid] for sid in cids], dtype=np.float64)
        raw5, raw1 = threshold(cal, .05), threshold(cal, .01)
        clean_semantic = semantic_by_view["clean"]
        fusion, fusion_fit = make_fusion(clean_semantic, raw, cids)
        fit_meta[key] = {"raw_threshold_5pct": raw5, "raw_threshold_1pct": raw1,
                         "fusion": fusion_fit}
        endpoint_scores[key]["__fusion_clean"] = fusion
        endpoint_scores[key]["__raw_cutoffs"] = {"5pct": raw5, "1pct": raw1}
        endpoint_scores[key]["__fusion_cutoffs"] = {"5pct": fusion_fit["threshold_5pct"],
                                                      "1pct": fusion_fit["threshold_1pct"]}
        for view, values in endpoint_scores[key].copy().items():
            if view.startswith("__") or view not in views or view == "clean":
                continue
            changed_fusion = apply_fusion(semantic_by_view[view], values, fusion_fit)
            endpoint_scores[key][f"__fusion_{view}"] = changed_fusion
    return endpoint_scores, endpoint_meta, fit_meta


def metric_row(seed, arm, score_kind, view, population, ids, pack, score_map, cutoff, row_sink):
    rows, logits = subset_rows_and_scores(pack, score_map, ids)
    summary = aggregate_rates(logits, rows, cutoff)
    for source in [*HELD, CONFIG["seen"], CONFIG["mix"]]:
        record = summary["groups"].get(source)
        if record is None:
            continue
        row_sink.append({
            "seed": seed, "arm": arm, "score": score_kind, "view": view, "population": population,
            "group": source, "hits": record["hit"], "n": record["n"], "rate": record["recall"],
            "fpr": summary["fpr"], "false_positives": summary["false_positives"],
            "real_n": summary["real_n"], "equal_fpr_recall": record["equal_fpr_recall"],
            "auc": record["auc"], "threshold": cutoff,
        })
    row_sink.append({
        "seed": seed, "arm": arm, "score": score_kind, "view": view, "population": population,
        "group": "__held_macro__", "hits": "", "n": "", "rate": summary["held_macro_recall"],
        "fpr": summary["fpr"], "false_positives": summary["false_positives"],
        "real_n": summary["real_n"], "equal_fpr_recall": summary["held_macro_equal_fpr_recall"],
        "auc": summary["held_macro_auc"], "threshold": cutoff,
    })
    return summary


def contrast_report(point, view_names):
    """Same-seed contrasts, then equal seed/source averages and leave-one-out checks."""
    reports = {}
    for score_kind, values in point.items():
        by_seed = {}
        per_source = {}
        for seed in CONFIG["seeds"]:
            by_seed[str(seed)] = {}
            for view in view_names:
                arms = values.get(seed, {}).get(view, {})
                if all(a in arms and arms[a] is not None
                       for a in ("OD", "OC", "SD", "SC", "TD", "TC")):
                    by_seed[str(seed)][view] = paired_contrasts({seed: {view: arms}})[seed][view]
            for source in HELD:
                per_source.setdefault(source, {})
                per_source[source][str(seed)] = {}
                for view in view_names:
                    arms = values.get(seed, {}).get(f"{view}:{source}", {})
                    if all(a in arms and arms[a] is not None
                           for a in ("OD", "OC", "SD", "SC", "TD", "TC")):
                        per_source[source][str(seed)][view] = paired_contrasts(
                            {seed: {view: arms}})[seed][view]
        report = {"per_seed": by_seed, "per_source_per_seed": per_source}
        scalar_names = ("TD_minus_SD", "TC_minus_SC", "I", "S_minus_O_D",
                        "S_minus_O_C", "T_minus_O_D", "T_minus_O_C")
        for view in view_names:
            vals = {name: [by_seed[str(seed)][view][name] for seed in CONFIG["seeds"]
                           if view in by_seed[str(seed)] and
                           by_seed[str(seed)][view][name] is not None]
                    for name in scalar_names}
            report.setdefault("mean_by_view", {})[view] = {
                name: float(np.mean(items)) if items else None for name, items in vals.items()
            }
            report.setdefault("leave_one_seed_out", {})[view] = {
                name: {str(skip): float(np.mean([by_seed[str(seed)][view][name]
                                                  for seed in CONFIG["seeds"]
                                                  if seed != skip and view in by_seed[str(seed)]]))
                       for skip in CONFIG["seeds"]
                       if sum(view in by_seed[str(seed)] for seed in CONFIG["seeds"]) >= 3}
                for name in scalar_names
            }
        for source, seeds in per_source.items():
            report.setdefault("mean_by_source", {})[source] = {
                view: {
                    name: float(np.mean([seeds[str(seed)][view][name] for seed in CONFIG["seeds"]
                                         if view in seeds[str(seed)]]))
                    for name in scalar_names
                    if any(view in seeds[str(seed)] for seed in CONFIG["seeds"])
                }
                for view in view_names
            }
        # The paired persistence contrast uses the same samples and seeds for each view.
        if "clean_common_crf32" in view_names and "crf32" in view_names:
            p_by_seed = {}
            p_by_source = {}
            for seed in CONFIG["seeds"]:
                clean = by_seed[str(seed)].get("clean_common_crf32")
                changed = by_seed[str(seed)].get("crf32")
                if clean and changed:
                    p_by_seed[str(seed)] = changed["I"] - clean["I"]
            for source, seeds in per_source.items():
                vals = []
                for seed in CONFIG["seeds"]:
                    cl = seeds[str(seed)].get("clean_common_crf32")
                    ch = seeds[str(seed)].get("crf32")
                    if cl and ch:
                        val = ch["I"] - cl["I"]
                        p_by_source.setdefault(source, {})[str(seed)] = val
                        vals.append(val)
                if vals:
                    p_by_source[source]["mean"] = float(np.mean(vals))
            report["P_I_crf_minus_clean_common"] = {
                "per_seed": p_by_seed,
                "mean": float(np.mean(list(p_by_seed.values()))) if p_by_seed else None,
                "per_source": p_by_source,
            }
        reports[score_kind] = report
    return reports


def retention(clean_scores, changed_scores, clean_cutoff, changed_cutoff, ids, rows):
    labels = np.array([rows[sid]["label"] for sid in ids], dtype=np.int64)
    clean = np.array([clean_scores[sid] > clean_cutoff for sid in ids])
    changed = np.array([changed_scores[sid] > changed_cutoff for sid in ids])
    fake = labels == 1
    common_hits = int(np.count_nonzero(fake & clean))
    retained = int(np.count_nonzero(fake & clean & changed))
    return {"common_clean_hits": common_hits, "retained_hits": retained,
            "retention": (retained / common_hits) if common_hits else None,
            "changed_hits": int(np.count_nonzero(fake & changed)), "fake_n": int(np.count_nonzero(fake))}


def score_bundle(seed, arm, view, values):
    key = (seed, arm)
    if view == "clean":
        return values[key]["clean"], values[key]["__fusion_clean"]
    return values[key][view], values[key][f"__fusion_{view}"]


def save_csv(path, rows):
    columns = ["seed", "arm", "score", "view", "population", "group", "hits", "n", "rate",
               "fpr", "false_positives", "real_n", "equal_fpr_recall", "auc", "threshold"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def required_endpoint_keys():
    """The sealed endpoint matrix required for a full run (27 models × 4 views)."""
    return [(seed, arm, view)
            for seed in CONFIG["seeds"] for arm in ALL_ARMS for view in ALL_VIEWS]


def collect_endpoint_inventory(run_dir):
    """Inventory endpoint and ready sidecars without opening any prediction data."""
    missing, hashes = [], {}
    for seed, arm, view in required_endpoint_keys():
        path = run_dir / "train" / f"seed{seed}" / arm / f"{view}.npz"
        ready_path = path.with_suffix(".ready.json")
        key = f"{seed}/{arm}/{view}"
        if path.is_file() and ready_path.is_file():
            hashes[key] = {"npz": sha(path), "ready": sha(ready_path)}
        else:
            missing.append(key)
    return missing, hashes


def evaluate(project, output, mode, commit):
    project = project.resolve()
    run_dir = project / CONFIG["run"]
    data_dir = run_dir / "data"
    source_manifest = project / CONFIG["source_manifest"]
    n3 = original(source_manifest)
    disk(output.parent)
    output.mkdir(parents=True, exist_ok=False)
    clean = load_view(data_dir, "clean", n3)
    input_meta = {"clean": {"path": str(data_dir / "clean.pt"), **clean["seal"]},
                  "source_manifest": {"path": str(source_manifest), "sha256": sha(source_manifest)}}
    refs_path = ref_cache_path(run_dir)
    if mode == "refs":
        require(not refs_path.exists() and not refs_path.with_suffix(".json").exists(), "references already fitted")
        _, ref_scores, ref_meta = build_references(
            project, run_dir, n3, source_manifest, data_dir, commit)
    elif not refs_path.exists():
        raise ValueError("references are absent; run refs first")
    else:
        sem_scores, statistics_scores, ref_meta = load_references(run_dir, clean, commit)
        ref_scores = {"semantic": sem_scores, "statistics": statistics_scores}
    input_meta["references"] = {"path": str(refs_path), "sha256": sha(refs_path)}
    if mode == "refs":
        json_dump(output / "receipt.json", {
            "verified": True, "mode": mode, "run_type": CONFIG["run"], "reference": ref_meta,
            "inputs": input_meta, "code_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        })
        return

    packs = {"clean": clean}
    clean_rows = clean["rows"]
    for view in ("crf32", "scale320", "scale480"):
        p = data_dir / f"{view}.pt"
        if p.exists() and (data_dir / f"{view}.ready.json").exists():
            packs[view] = load_view(data_dir, view, n3, clean_rows)
            input_meta[view] = {"path": str(p), **packs[view]["seal"]}
    ref_scores_by_view = {}
    for view, pack in packs.items():
        if view == "clean":
            ref_scores_by_view[view] = ref_scores
        else:
            ref_scores_by_view[view] = {}
            for name in ("semantic", "statistics"):
                vals = apply_reference_model(pack["features"][name], ref_meta["model"][name])
                ref_scores_by_view[view][name] = {sid: float(vals[i]) for i, sid in enumerate(pack["ids"])}
    sem_scores_by_view = {view: scores["semantic"] for view, scores in ref_scores_by_view.items()}
    view_names = ["clean"]
    for view in ALL_VIEWS[1:]:
        if view in packs:
            view_names.append(view)
            if view == "crf32":
                view_names.append("clean_common_crf32")
    values, metadata, fit_meta = per_seed_view(project, data_dir, clean, packs, sem_scores_by_view)
    missing, endpoint_hashes = collect_endpoint_inventory(run_dir)
    if mode == "full" and missing:
        raise ValueError("full mode requires every endpoint: " + ", ".join(missing))
    if mode == "full":
        require(set(packs)==set(ALL_VIEWS) and all(set(v)==set(ALL_VIEWS) for v in metadata.values()),
                "full mode requires all four verified input views")

    table_rows, point = [], {"raw": {}, "fusion": {}}
    ref_cutoffs = {}
    cal_ids = calibration_ids(clean)
    for name in ("semantic", "statistics"):
        clean_ref = ref_scores_by_view["clean"][name]
        cutoff5 = threshold(np.array([clean_ref[sid] for sid in cal_ids]), .05)
        cutoff1 = threshold(np.array([clean_ref[sid] for sid in cal_ids]), .01)
        ref_cutoffs[name] = {"5pct": cutoff5, "1pct": cutoff1}
        for view, pack in packs.items():
            if view == "clean":
                ids = development_ids(clean)
                population = "all_clean_development"
            else:
                ids, _, _ = check_populations(clean, pack)
                ids = [sid for sid in ids if sid in ref_scores_by_view[view][name]]
                population = "common_with_clean"
            metric_row("REF", name.upper(), "raw", view, population, ids, pack,
                       ref_scores_by_view[view][name], cutoff5, table_rows)
            if view == "crf32":
                metric_row("REF", name.upper(), "raw", "clean_common_crf32",
                           "same_ids_as_crf32", ids, clean, clean_ref, cutoff5, table_rows)
    summaries, paired, heldouts, extra_retention, errors = {}, {}, {}, {}, []
    for seed in CONFIG["seeds"]:
        summaries[str(seed)] = {}
        for arm in ALL_ARMS:
            key = (seed, arm)
            if "clean" not in values[key]:
                continue
            raw_cut = values[key]["__raw_cutoffs"]["5pct"]
            fusion_cut = values[key]["__fusion_cutoffs"]["5pct"]
            for view, pack in packs.items():
                if view not in values[key]:
                    continue
                if view == "clean":
                    common_ids = development_ids(clean)
                    clean_view = pack
                    pop_label = "all_clean_development"
                else:
                    common_ids, clean_all_ids, changed_ids = check_populations(clean, pack)
                    common_ids = sorted(set(common_ids) & set(values[key][view]))
                    clean_view = clean
                    pop_label = "common_with_clean"
                    point["raw"].setdefault(seed, {})
                    point["fusion"].setdefault(seed, {})
                raw_scores = values[key][view]
                fusion_scores = values[key][f"__fusion_{view}"]
                ids = [sid for sid in common_ids if sid in raw_scores and sid in fusion_scores]
                if view == "clean":
                    point["raw"].setdefault(seed, {})
                    point["fusion"].setdefault(seed, {})
                for score_kind, scoremap, cutoff in (("raw", raw_scores, raw_cut),
                                                      ("fusion", fusion_scores, fusion_cut)):
                    summary = metric_row(seed, arm, score_kind, view, pop_label, ids, pack,
                                         scoremap, cutoff, table_rows)
                    summaries[str(seed)].setdefault(view, {}).setdefault(arm, {})[score_kind] = summary
                    point[score_kind].setdefault(seed, {}).setdefault(view, {})[arm] = summary["held_macro_recall"]
                    for source, record in summary["groups"].items():
                        point[score_kind][seed].setdefault(f"{view}:{source}", {})[arm] = record["recall"]
                    if view == "crf32":
                        clean_map = values[key]["clean"] if score_kind == "raw" else values[key]["__fusion_clean"]
                        clean_original_cut = raw_cut if score_kind == "raw" else fusion_cut
                        clean_common = metric_row(seed, arm, score_kind, "clean_common_crf32",
                                                  "same_ids_as_crf32", ids, clean, clean_map,
                                                  clean_original_cut, table_rows)
                        summaries[str(seed)].setdefault("clean_common_crf32", {}).setdefault(arm, {})[
                            score_kind] = clean_common
                        point[score_kind][seed].setdefault("clean_common_crf32", {})[arm] = \
                            clean_common["held_macro_recall"]
                        for source, record in clean_common["groups"].items():
                            point[score_kind][seed].setdefault(f"clean_common_crf32:{source}", {})[
                                arm] = record["recall"]
                        paired_key = f"{seed}/{arm}/{score_kind}"
                        trans = paired_transition(
                            np.array([clean_map[sid] for sid in ids]),
                            np.array([scoremap[sid] for sid in ids]), ids,
                            np.array([clean["rows"][sid]["label"] for sid in ids]),
                            clean_original_cut)
                        paired[paired_key] = trans
                        heldouts[paired_key] = {
                            "clean_full": summaries[str(seed)]["clean"][arm][score_kind]["held_macro_recall"],
                            "clean_common": clean_common["held_macro_recall"],
                            "crf32_common": summary["held_macro_recall"],
                            "clean_common_minus_crf32": clean_common["held_macro_recall"] -
                                                          summary["held_macro_recall"],
                        }
                        extra_retention[paired_key] = retention(
                            clean_map, scoremap, clean_original_cut, clean_original_cut, ids, clean["rows"])
                    if view == "clean" or view == "crf32":
                        # Keep the continuous reference and both branches in the same
                        # seed/view/source table so that source-wise interaction is auditable.
                        if score_kind == "raw":
                            for ref_name in ("semantic", "statistics"):
                                refmap = ref_scores_by_view[view][ref_name]
                                refcut = ref_cutoffs[ref_name]["5pct"]
                                ref_summary = aggregate_rates(
                                    np.array([refmap[sid] for sid in ids]),
                                    [pack["rows"][sid] for sid in ids], refcut)
                                point[score_kind].setdefault(seed, {}).setdefault(view, {})[
                                    f"REF_{ref_name.upper()}"] = ref_summary["held_macro_recall"]
                                for src, rec in ref_summary["groups"].items():
                                    point[score_kind][seed].setdefault(f"{view}:{src}", {})[
                                        f"REF_{ref_name.upper()}"] = rec["recall"]
            if "crf32" not in packs:
                continue
    contrasts = contrast_report(point, view_names)

    bootstrap_report = None
    if not missing and "crf32" in packs:
        bootstrap_report = {
            "frozen": paired_bootstrap(
                clean, packs["crf32"], values, sem_scores_by_view, fit_meta,
                recalibrate=False),
            "recalibrated": paired_bootstrap(
                clean, packs["crf32"], values, sem_scores_by_view, fit_meta,
                recalibrate=True),
        }

    # Paired branch rescue on shared clean and changed populations.
    branch_rescue = {}
    if all((seed, arm) in values and "clean" in values[(seed, arm)] for seed in CONFIG["seeds"]
           for arm in ("SD", "TD")):
        for seed in CONFIG["seeds"]:
            for view in ("clean", "crf32"):
                if view not in packs or any(view not in values[(seed, arm)] for arm in ("SD", "TD")):
                    continue
                if view == "clean":
                    ids = development_ids(clean)
                else:
                    ids = sorted(set(development_ids(packs[view])) & set(development_ids(clean)))
                ids = [sid for sid in ids if sid in values[(seed, "SD")][view] and sid in values[(seed, "TD")][view]]
                labels = np.array([clean["rows"][sid]["label"] for sid in ids])
                semantic = ref_scores_by_view[view]["semantic"]
                sem_cut = ref_cutoffs["semantic"]["5pct"]
                for arm in ("SD", "TD"):
                    raw_map = values[(seed, arm)][view]
                    fusion_map = values[(seed, arm)][f"__fusion_{view}"]
                    temp_cut = values[(seed, arm)]["__raw_cutoffs"]["5pct"]
                    fusion_cut = values[(seed, arm)]["__fusion_cutoffs"]["5pct"]
                    branch_rescue[f"{seed}/{view}/{arm}"] = rescue_counts(
                        np.array([semantic[sid] for sid in ids]),
                        np.array([raw_map[sid] for sid in ids]),
                        np.array([fusion_map[sid] for sid in ids]), labels,
                        sem_cut, temp_cut, fusion_cut)

    score_checks = {
        "endpoint_files": endpoint_hashes, "missing_endpoints": missing,
        "endpoint_metadata": {f"{seed}/{arm}/{view}": meta for (seed, arm), v in metadata.items()
                              for view, meta in v.items()},
        "calibration_and_fusion": {f"{seed}/{arm}": meta for (seed, arm), meta in fit_meta.items()},
    }
    report = {
        "verified": not missing, "mode": mode, "type": "exposed_development",
        "population": {"held_sources": list(HELD), "known_pika": CONFIG["seen"],
                       "mixed_wildscrape": CONFIG["mix"]},
        "rates": summaries, "paired_transition": paired, "same_model_retention": extra_retention,
        "semantic_temporal_rescue": branch_rescue, "contrasts": contrasts,
        "bootstrap": bootstrap_report,
        "missing_endpoints": missing,
        "not_evaluated": {
            "unavailable_views": [view for view in ALL_VIEWS if view not in packs],
            "unavailable_arms": [arm for arm in ALL_ARMS
                                 if not any((seed, arm) in values and
                                            "clean" in values[(seed, arm)]
                                            for seed in CONFIG["seeds"])],
            "note": "single CRF32 view is a development coding probe, not a social-platform claim",
        },
    }
    json_dump(output / "results.json", report)
    save_csv(output / "per_source_metrics.csv", table_rows)
    receipt = {
        "verified": not missing, "mode": mode, "type": "exposed_development",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit": commit, "project": str(project), "run": CONFIG["run"],
        "python": platform.python_version(), "numpy": np.__version__,
        "cpu_threads": 2, "gpu_visible": False,
        "inputs": input_meta, "references": ref_meta, "endpoints": score_checks,
        "output_sha256": {"results.json": sha(output / "results.json"),
                          "per_source_metrics.csv": sha(output / "per_source_metrics.csv")},
        "code_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    }
    json_dump(output / "receipt.json", receipt)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("refs", "partial", "full"))
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(argv)
    require(isinstance(args.commit, str) and len(args.commit) in (7, 40) and
            all(ch in "0123456789abcdef" for ch in args.commit), "invalid commit identifier")
    tag = args.tag or (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8])
    require(tag and all(ch.isalnum() or ch in "-_" for ch in tag), "unsafe output tag")
    out = args.project.resolve() / CONFIG["run"] / "eval" / args.commit / tag
    evaluate(args.project, out, args.mode, args.commit)
    print(json.dumps({"status": "complete", "mode": args.mode, "output": str(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
