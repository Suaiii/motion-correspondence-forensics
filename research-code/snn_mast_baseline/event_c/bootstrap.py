"""Paired ancestor and seed bootstrap for Event-C development evaluation.

The bootstrap is deliberately kept independent from the CSV/reporting layer.  It
resamples complete ancestor blocks within each source, uses the same sampled
rows for all arms and clean/CRF32 views, and resamples complete model seeds.
This makes the returned contrasts paired at every level where the point
estimate is paired.
"""

from __future__ import annotations

import numpy as np

from contract import CONFIG, HELD, REAL, require
from metrics import threshold


_ARMS = ("OD", "OC", "SD", "SC", "TD", "TC")
_SCORE_KINDS = ("raw", "fusion")
_VIEWS = ("clean", "crf32")
_CONTRASTS = ("TD_minus_SD", "TC_minus_SC", "I")


def _interval(values):
    x = np.asarray(values, dtype=np.float64)
    require(x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all(),
            "invalid bootstrap vector")
    return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]


def _threshold_rows(scores, alpha):
    """Threshold each row using the same strict-greater rule as ``metrics``."""
    x = np.asarray(scores, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] > 0 and np.isfinite(x).all(),
            "invalid calibration matrix")
    rank = min(x.shape[1] - 1, int(np.floor(alpha * x.shape[1])))
    return np.partition(x, x.shape[1] - 1 - rank, axis=1)[:, x.shape[1] - 1 - rank]


def _source(row):
    return row["generator"] if row["label"] == 1 else row["real_source"]


def _populations(rows, ids):
    """Return one sample ID per ancestor for every source in the paired set."""
    by_source = {REAL: {}, **{source: {} for source in HELD}}
    for sid in ids:
        require(sid in rows, f"bootstrap ID missing from rows: {sid}")
        row = rows[sid]
        source = _source(row)
        if source not in by_source:
            continue
        by_source[source].setdefault(row["ancestor_id"], []).append(sid)
    output = {}
    for source, ancestors in by_source.items():
        require(ancestors, f"bootstrap population missing {source}")
        require(all(len(items) == 1 for items in ancestors.values()),
                f"multiple rows from one ancestor in bootstrap source {source}")
        output[source] = np.asarray([items[0] for _, items in sorted(ancestors.items())],
                                    dtype=object)
    return output


def _draw_populations(rng, populations, draws):
    """Sample each source's ancestors with replacement, preserving source size."""
    sampled = {}
    for source, ids in populations.items():
        index = rng.integers(0, len(ids), size=(draws, len(ids)))
        sampled[source] = ids[index]
    return sampled


def _map_values(mapping, ids):
    return np.asarray([mapping[sid] for sid in ids], dtype=np.float64)


def _validate_inputs(clean, crf, values, semantic_by_view, fit_meta):
    require(crf is not None, "CRF32 is required for paired bootstrap")
    require(set(semantic_by_view) >= set(_VIEWS), "semantic scores missing a view")
    clean_dev = {sid for sid, row in clean["rows"].items()
                 if row["split"] == "development_test"}
    crf_dev = {sid for sid, row in crf["rows"].items()
               if row["split"] == "development_test"}
    paired_ids = sorted(clean_dev & crf_dev)
    require(paired_ids, "clean/CRF32 development intersection is empty")
    for sid in paired_ids:
        # The cache verifier checks this normally; repeat the identity check here
        # so bootstrap cannot silently pair two different media rows.
        left = clean["rows"][sid]
        right = crf["rows"][sid]
        require(left["ancestor_id"] == right["ancestor_id"] and
                left["expected_sha256"] == right["expected_sha256"] and
                left["label"] == right["label"] and
                left["generator"] == right["generator"] and
                left["real_source"] == right["real_source"],
                f"clean/CRF32 identity mismatch for {sid}")
    cal_ids = [sid for sid, row in clean["rows"].items()
               if row["split"] == "calibration" and row["label"] == 0]
    require(cal_ids, "no real calibration samples")
    for key in [(seed, arm) for seed in CONFIG["seeds"] for arm in _ARMS]:
        require(key in values and key in fit_meta, f"missing endpoint metadata {key}")
        require("clean" in values[key] and "crf32" in values[key],
                f"missing clean/CRF32 endpoint {key}")
        for view in _VIEWS:
            require(set(paired_ids) <= set(values[key][view]),
                    f"{key}/{view}: missing paired endpoint rows")
        for field in ("__raw_cutoffs", "__fusion_cutoffs"):
            require(field in values[key], f"{key}: missing {field}")
        require("fusion" in fit_meta[key], f"{key}: missing fusion fit")
    for view in _VIEWS:
        require(set(paired_ids) <= set(semantic_by_view[view]),
                f"semantic scores missing paired {view} rows")
    for sid in cal_ids:
        require(sid in semantic_by_view["clean"], "semantic scores missing calibration row")
        for seed in CONFIG["seeds"]:
            for arm in _ARMS:
                require(sid in values[(seed, arm)]["clean"],
                        f"endpoint missing calibration row {seed}/{arm}/{sid}")
    return paired_ids, cal_ids


def _score_map(values, key, score_kind, view, sem_map, fit):
    if score_kind == "raw":
        return values[key][view]
    temporal = values[key][view]
    return {
        sid: .5 * ((sem_map[sid] - fit["semantic_mean"]) / fit["semantic_std"] +
                   (temporal[sid] - fit["temporal_mean"]) / fit["temporal_std"])
        for sid in temporal
    }


def paired_bootstrap(clean, crf, values, semantic_by_view, fit_meta, draws=None, seed=None,
                     recalibrate=False, chunk_size=32):
    """Return paired ancestor/seed bootstrap intervals for C's primary contrasts.

    ``values`` and ``fit_meta`` are the dictionaries emitted by
    :func:`evaluate.per_seed_view`.  `draws` is intentionally modest by default
    in config but can be overridden for a smoke test.  ``chunk_size`` is kept in
    the API for compatibility; calculation is already bounded by the number of
    development rows and uses no GPU.
    """
    del chunk_size  # retained for a stable caller API
    draws = int(draws or CONFIG["bootstrap"]["draws"])
    seed = int(CONFIG["bootstrap"]["seed"] if seed is None else seed)
    require(draws >= 2, "bootstrap requires at least two draws")
    paired_ids, cal_ids = _validate_inputs(clean, crf, values, semantic_by_view, fit_meta)

    views = {"clean": clean, "crf32": crf}
    populations = _populations(clean["rows"], paired_ids)
    rng = np.random.default_rng(seed + (1 if recalibrate else 0))
    # Draw the ancestor IDs once and reuse them for both views.  This is the
    # paired clean/CRF32 design; drawing each view independently would add
    # avoidable Monte Carlo noise to P_I.
    sampled_ids = _draw_populations(rng, populations, draws)
    sampled = {"clean": sampled_ids, "crf32": sampled_ids}
    seed_ids = list(CONFIG["seeds"])
    seed_choice = rng.integers(0, len(seed_ids), size=(draws, len(seed_ids)))

    # A calibration replicate is shared by all arms, seeds and views in a draw.
    # This is the paired calibration uncertainty specified in the protocol.
    if recalibrate:
        cal_choice = rng.integers(0, len(cal_ids), size=(draws, len(cal_ids)))
    else:
        cal_choice = None

    # Per-cell arrays: [draw, selected seed, source] for source recall and
    # [draw, selected seed] for the real false-positive rate.
    cell = {kind: {view: {arm: {} for arm in _ARMS} for view in views}
            for kind in _SCORE_KINDS}
    fpr = {kind: {view: {arm: np.zeros(draws) for arm in _ARMS} for view in views}
           for kind in _SCORE_KINDS}
    source_order = list(HELD)

    def original_scores(kind, view_name, arm):
        """Per-seed point estimates on the unsampled paired population."""
        per_seed = []
        fprs = []
        for model_seed in seed_ids:
            key = (model_seed, arm)
            score_map = _score_map(values, key, kind, view_name,
                                   semantic_by_view[view_name],
                                   fit_meta[key]["fusion"])
            cut = values[key]["__raw_cutoffs" if kind == "raw" else
                          "__fusion_cutoffs"]["5pct"]
            per_source = []
            real_ids = populations[REAL]
            fprs.append(float(np.mean([score_map[sid] > cut for sid in real_ids])))
            for source in source_order:
                ids = populations[source]
                per_source.append(float(np.mean([score_map[sid] > cut for sid in ids])))
            per_seed.append(per_source)
        arr = np.asarray(per_seed, dtype=np.float64)
        return {
            "fpr": float(np.mean(fprs)),
            "source": arr,
            "macro": arr.mean(axis=1),
        }

    point = {kind: {view: {} for view in views} for kind in _SCORE_KINDS}
    for kind in _SCORE_KINDS:
        for view_name in views:
            for arm in _ARMS:
                point[kind][view_name][arm] = original_scores(kind, view_name, arm)

    for kind in _SCORE_KINDS:
        for view_name, pack in views.items():
            sem_map = semantic_by_view[view_name]
            for arm in _ARMS:
                # shape: [draw, seed, source]
                recall = np.zeros((draws, len(seed_ids), len(source_order)), dtype=np.float64)
                fp = np.zeros((draws, len(seed_ids)), dtype=np.float64)
                for seed_idx, model_seed in enumerate(seed_ids):
                    key = (model_seed, arm)
                    temporal_map = values[key][view_name]
                    if recalibrate:
                        temporal_cal = np.asarray(
                            [values[key]["clean"][sid] for sid in cal_ids], dtype=np.float64
                        )[cal_choice]
                        semantic_cal = np.asarray(
                            [semantic_by_view["clean"][sid] for sid in cal_ids], dtype=np.float64
                        )[cal_choice]
                        if kind == "raw":
                            cuts = _threshold_rows(temporal_cal, .05)
                            sm = ss = tm = ts = None
                        else:
                            sm = semantic_cal.mean(axis=1)
                            ss = np.maximum(semantic_cal.std(axis=1),
                                            CONFIG["references"]["std_floor"])
                            tm = temporal_cal.mean(axis=1)
                            ts = np.maximum(temporal_cal.std(axis=1),
                                            CONFIG["references"]["std_floor"])
                            cuts = _threshold_rows(
                                .5 * ((semantic_cal - sm[:, None]) / ss[:, None] +
                                      (temporal_cal - tm[:, None]) / ts[:, None]), .05)
                    else:
                        field = "__raw_cutoffs" if kind == "raw" else "__fusion_cutoffs"
                        cuts = np.full(draws, values[key][field]["5pct"], dtype=np.float64)
                    for source_idx, source in enumerate(source_order):
                        ids = sampled[view_name][source]
                        matrix = np.asarray([[temporal_map[sid] for sid in row] for row in ids],
                                            dtype=np.float64)
                        if kind == "fusion":
                            semantic_matrix = np.asarray(
                                [[sem_map[sid] for sid in row] for row in ids],
                                dtype=np.float64)
                            if recalibrate:
                                matrix = .5 * ((semantic_matrix - sm[:, None]) / ss[:, None] +
                                               (matrix - tm[:, None]) / ts[:, None])
                            else:
                                params = fit_meta[key]["fusion"]
                                matrix = .5 * (
                                    (semantic_matrix - params["semantic_mean"]) /
                                    params["semantic_std"] +
                                    (matrix - params["temporal_mean"]) /
                                    params["temporal_std"])
                        recall[:, seed_idx, source_idx] = (matrix > cuts[:, None]).mean(axis=1)
                    real_matrix = np.asarray(
                        [[temporal_map[sid] for sid in row]
                         for row in sampled[view_name][REAL]],
                        dtype=np.float64)
                    if kind == "fusion":
                        semantic_matrix = np.asarray(
                            [[sem_map[sid] for sid in row]
                             for row in sampled[view_name][REAL]], dtype=np.float64)
                        if recalibrate:
                            real_matrix = .5 * (
                                (semantic_matrix - sm[:, None]) / ss[:, None] +
                                (real_matrix - tm[:, None]) / ts[:, None])
                        else:
                            params = fit_meta[key]["fusion"]
                            real_matrix = .5 * (
                                (semantic_matrix - params["semantic_mean"]) /
                                params["semantic_std"] +
                                (real_matrix - params["temporal_mean"]) /
                                params["temporal_std"])
                    fp[:, seed_idx] = (real_matrix > cuts[:, None]).mean(axis=1)
                cell[kind][view_name][arm] = recall
                fpr[kind][view_name][arm] = fp

    output = {
        "draws": draws, "seed": seed, "calibration_resampled": bool(recalibrate),
        "estimands": {}, "mean_actual_fpr": {},
    }
    for kind in _SCORE_KINDS:
        output["estimands"][kind] = {}
        output["mean_actual_fpr"][kind] = {}
        for view in views:
            output["estimands"][kind][view] = {}
            output["mean_actual_fpr"][kind][view] = {}
            for arm in _ARMS:
                vals = fpr[kind][view][arm]
                vals = vals[np.arange(draws)[:, None], seed_choice].mean(axis=1)
                output["mean_actual_fpr"][kind][view][arm] = {
                    "point": point[kind][view][arm]["fpr"],
                    "interval95": _interval(vals)
                }
            for name in _CONTRASTS:
                # Select a complete seed block in each draw, then average source
                # recalls.  Every contrast uses the same seed choice.
                td = cell[kind][view]["TD"]
                sd = cell[kind][view]["SD"]
                tc = cell[kind][view]["TC"]
                sc = cell[kind][view]["SC"]
                delta_d = td - sd
                delta_c = tc - sc
                contrast = delta_d - delta_c if name == "I" else (
                    delta_d if name == "TD_minus_SD" else delta_c)
                chosen = contrast[np.arange(draws)[:, None], seed_choice]
                vals = chosen.mean(axis=(1, 2))
                output["estimands"][kind][view][name] = {
                    "point": float(np.mean([
                        point[kind][view]["TD"]["source"][:, :].mean(axis=1)[i] -
                        point[kind][view]["SD"]["source"][:, :].mean(axis=1)[i]
                        if name == "TD_minus_SD" else
                        point[kind][view]["TC"]["source"][:, :].mean(axis=1)[i] -
                        point[kind][view]["SC"]["source"][:, :].mean(axis=1)[i]
                        for i in range(len(seed_ids))
                    ])) if name != "I" else float(np.mean(
                        (point[kind][view]["TD"]["source"].mean(axis=1) -
                         point[kind][view]["SD"]["source"].mean(axis=1)) -
                        (point[kind][view]["TC"]["source"].mean(axis=1) -
                         point[kind][view]["SC"]["source"].mean(axis=1))
                    )),
                    "interval95": _interval(vals)
                }

        clean_draw = ((cell[kind]["clean"]["TD"] - cell[kind]["clean"]["SD"]) -
                      (cell[kind]["clean"]["TC"] - cell[kind]["clean"]["SC"]))
        crf_draw = ((cell[kind]["crf32"]["TD"] - cell[kind]["crf32"]["SD"]) -
                    (cell[kind]["crf32"]["TC"] - cell[kind]["crf32"]["SC"]))
        clean_draw = clean_draw[np.arange(draws)[:, None], seed_choice].mean(axis=(1, 2))
        crf_draw = crf_draw[np.arange(draws)[:, None], seed_choice].mean(axis=(1, 2))
        persistence = crf_draw - clean_draw
        clean_point = ((point[kind]["clean"]["TD"]["source"].mean(axis=1) -
                        point[kind]["clean"]["SD"]["source"].mean(axis=1)) -
                       (point[kind]["clean"]["TC"]["source"].mean(axis=1) -
                        point[kind]["clean"]["SC"]["source"].mean(axis=1)))
        crf_point = ((point[kind]["crf32"]["TD"]["source"].mean(axis=1) -
                      point[kind]["crf32"]["SD"]["source"].mean(axis=1)) -
                     (point[kind]["crf32"]["TC"]["source"].mean(axis=1) -
                      point[kind]["crf32"]["SC"]["source"].mean(axis=1)))
        output["estimands"][kind]["P_I_crf_minus_clean_common"] = {
            "point": float(np.mean(crf_point - clean_point)),
            "interval95": _interval(persistence)
        }
    return output

