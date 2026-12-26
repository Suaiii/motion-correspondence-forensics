"""Offline ancestor recheck; NumPy-only threshold, AUC and bootstrap implementation.

The label, score and resampling primitives are from the independent factor1
checker. The coordinator added the ID adapters, contrasts and fusion replay.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

HELD_SOURCES = (
    "Crafter", "Gen2", "HotShot", "Lavie", "ModelScope", "MoonValley",
    "MorphStudio", "Show_1", "Sora",
)
REAL_SOURCE = "kinetics400"
DEFAULT_DEV_SPLIT = "development_test"
DEFAULT_CAL_SPLIT = "calibration"
VIEWS = ("clean", "crf32")


def _text(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return str(x)


def source_of(row: dict[str, Any]) -> str:
    g = row.get("generator")
    if g not in (None, ""):
        return _text(g)
    r = row.get("real_source")
    if r in (None, ""):
        raise ValueError(f"row {row['sample_id']} has no generator or real_source")
    return _text(r)


def is_real_label(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return not bool(value)
    if isinstance(value, (int, np.integer, float, np.floating)):
        if float(value) in (0.0, 1.0):
            return float(value) == 0.0
    s = _text(value).strip().lower()
    if s in {"0", "real", "authentic", "genuine"}:
        return True
    if s in {"1", "fake", "generated", "synthetic"}:
        return False
    raise ValueError(f"unrecognized label value: {value!r}")


def cutoff_rank(scores: np.ndarray, rank_desc: int) -> float:
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 1 or len(a) < rank_desc or not np.isfinite(a).all():
        raise ValueError(f"need at least {rank_desc} finite calibration scores")
    return float(np.sort(a)[-rank_desc])


def weighted_cutoff(scores: np.ndarray, counts: np.ndarray, rank_desc: int) -> np.ndarray:
    """Weighted descending order statistic for each bootstrap calibration draw."""
    a = np.asarray(scores, dtype=np.float64)
    w = np.asarray(counts, dtype=np.uint8)
    if w.ndim != 2 or w.shape[1] != len(a):
        raise ValueError("calibration multiplicity shape mismatch")
    order = np.argsort(-a)
    mass = np.cumsum(w[:, order], axis=1, dtype=np.uint16)
    ix = np.argmax(mass >= rank_desc, axis=1)
    return a[order[ix]]


def auc_fake_vs_real(real: np.ndarray, fake: np.ndarray) -> float:
    """Mann-Whitney AUROC with half credit for ties, without project code."""
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    if not len(real) or not len(fake):
        raise ValueError("AUROC requires both real and fake rows")
    ordered_real = np.sort(real)
    left = np.searchsorted(ordered_real, fake, side="left")
    right = np.searchsorted(ordered_real, fake, side="right")
    wins = left + 0.5 * (right - left)
    return float(np.mean(wins / len(real)))


def equal_fpr_recall(real: np.ndarray, fake: np.ndarray, target: float = 0.05) -> float:
    """Recall at an interpolated empirical real-score FPR target."""
    real = np.asarray(real, dtype=np.float64)
    fake = np.asarray(fake, dtype=np.float64)
    if not len(real) or not len(fake):
        raise ValueError("equal-FPR recall requires both real and fake rows")
    n_target = target * len(real)
    k = int(math.ceil(n_target))
    threshold = float(np.partition(real, -k)[-k])
    greater = int(np.count_nonzero(real > threshold))
    tied = int(np.count_nonzero(real == threshold))
    if tied == 0:
        raise AssertionError("partition threshold must be present in real scores")
    fraction = (n_target - greater) / tied
    return float(np.mean((fake > threshold) + fraction * (fake == threshold)))


def _eval_ids(
    rows: dict[str, dict[str, Any]],
    clean_map: dict[str, float],
    crf_map: dict[str, float],
    dev_split: str,
    held_sources: tuple[str, ...],
) -> tuple[dict[str, list[str]], list[str]]:
    common = set(clean_map) & set(crf_map)
    ids_by_group: dict[str, list[str]] = {}
    for source in (REAL_SOURCE, *held_sources):
        ids = [
            sid for sid in common
            if rows[sid]["split"] == dev_split and source_of(rows[sid]) == source
        ]
        ids.sort(key=lambda sid: (rows[sid]["ancestor_id"], sid))
        if not ids:
            raise ValueError(f"no paired {dev_split} rows for source {source!r}")
        ancestors = [rows[sid]["ancestor_id"] for sid in ids]
        if len(ancestors) != len(set(ancestors)):
            raise ValueError(f"multiple evaluation rows share an ancestor in {source}")
        expected_real = source == REAL_SOURCE
        if any(is_real_label(rows[sid]["label"]) != expected_real for sid in ids):
            raise ValueError(f"label/source mismatch in development source {source!r}")
        ids_by_group[source] = ids
    cal = sorted(
        sid for sid, row in rows.items()
        if row["split"] == DEFAULT_CAL_SPLIT and sid in clean_map
    )
    if len(cal) != 1000:
        raise ValueError(f"expected 1,000 clean calibration rows, found {len(cal)}")
    for sid in cal:
        if source_of(rows[sid]) != REAL_SOURCE or not is_real_label(rows[sid]["label"]):
            raise ValueError(f"calibration row is not a Kinetics real: {sid}")
    if len({rows[sid]["ancestor_id"] for sid in cal}) != len(cal):
        raise ValueError("calibration rows must be one per ancestor")
    return ids_by_group, cal


def _cell_metrics(
    row_scores: dict[str, float],
    ids_by_group: dict[str, list[str]],
    cal_ids: list[str],
    cal_scores: dict[str, float],
    held_sources: tuple[str, ...],
    rank_desc: int,
    motion_lte: float | None,
    rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cal_values = np.asarray([cal_scores[sid] for sid in cal_ids], dtype=np.float64)
    cut = cutoff_rank(cal_values, rank_desc)
    cut1 = cutoff_rank(cal_values, 11)
    grouped = {
        source: np.asarray([row_scores[sid] for sid in ids], dtype=np.float64)
        for source, ids in ids_by_group.items()
    }
    real = grouped[REAL_SOURCE]
    source_rows = {
        source: {
            "n": len(grouped[source]),
            "hits": int(np.count_nonzero(grouped[source] > cut)),
            "recall": float(np.mean(grouped[source] > cut)),
            "hits_rank11": int(np.count_nonzero(grouped[source] > cut1)),
            "recall_rank11": float(np.mean(grouped[source] > cut1)),
            "auc": auc_fake_vs_real(real, grouped[source]),
            "equal_fpr_recall": equal_fpr_recall(real, grouped[source], 0.05),
        }
        for source in held_sources
    }
    result: dict[str, Any] = {
        "threshold_rank51": cut,
        "threshold_rank11_diagnostic": cut1,
        "fpr": float(np.mean(real > cut)),
        "fpr_rank11_diagnostic": float(np.mean(real > cut1)),
        "macro_recall_held9": float(np.mean([source_rows[s]["recall"] for s in held_sources])),
        "macro_recall_rank11_diagnostic": float(
            np.mean([source_rows[s]["recall_rank11"] for s in held_sources])
        ),
        "macro_auc_held9": float(np.mean([source_rows[s]["auc"] for s in held_sources])),
        "macro_equal_5pct_fpr_recall": float(
            np.mean([source_rows[s]["equal_fpr_recall"] for s in held_sources])
        ),
        "sources": source_rows,
    }
    if motion_lte is not None and "mean_motion" in rows[next(iter(ids_by_group[REAL_SOURCE]))]:
        low_ids = [
            sid for sid in ids_by_group[REAL_SOURCE]
            if float(rows[sid]["mean_motion"]) <= motion_lte
        ]
        other_ids = [sid for sid in ids_by_group[REAL_SOURCE] if sid not in set(low_ids)]
        result["low_motion_real_fpr"] = (
            float(np.mean([row_scores[sid] > cut for sid in low_ids])) if low_ids else None
        )
        result["low_motion_real_n"] = len(low_ids)
        result["other_real_fpr"] = (
            float(np.mean([row_scores[sid] > cut for sid in other_ids])) if other_ids else None
        )
        result["other_real_n"] = len(other_ids)
    return result


def multiplicities(rng: np.random.Generator, draws: int, n: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("cannot resample an empty stratum")
    indices = rng.integers(n, size=(draws, n))
    indices += n * np.arange(draws, dtype=np.int64)[:, None]
    counts = np.bincount(indices.ravel(), minlength=draws * n).reshape(draws, n)
    if counts.max(initial=0) >= 256 or not np.all(counts.sum(axis=1) == n):
        raise ValueError("invalid ancestor multiplicities")
    return counts.astype(np.uint8)


def bootstrap_design(
    ids_by_group: dict[str, list[str]],
    cal_ids: list[str],
    rows: dict[str, dict[str, Any]],
    draws: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    group_counts = {
        source: multiplicities(rng, draws, len(ids))
        for source, ids in ids_by_group.items()
    }
    # The protocol's three seed multiplicities are consumed even though factor1
    # fits one deterministic model per cell and broadcasts it over seed slots.
    _ = multiplicities(rng, draws, 3)
    cal_counts = multiplicities(rng, draws, len(cal_ids))
    return group_counts, cal_counts


def _bootstrap_arm(
    arm_scores: dict[str, dict[str, float]],
    ids_by_group: dict[str, list[str]],
    cal_ids: list[str],
    group_counts: dict[str, np.ndarray],
    cal_counts: np.ndarray,
    rank_desc: int,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    fixed_cut = cutoff_rank(
        np.asarray([arm_scores["clean"][sid] for sid in cal_ids]), rank_desc
    )
    recal_cut = weighted_cutoff(
        np.asarray([arm_scores["clean"][sid] for sid in cal_ids]),
        cal_counts, rank_desc,
    )
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for view in VIEWS:
        out[view] = {"frozen": {}, "recalibrated": {}}
        for source, ids in ids_by_group.items():
            values = np.asarray([arm_scores[view][sid] for sid in ids], dtype=np.float64)
            weights = group_counts[source]
            frozen_hits = values > fixed_cut
            out[view]["frozen"][source] = (
                weights.astype(np.int32) @ frozen_hits.astype(np.int32)
            ) / len(ids)
            recal_hits = values[None, :] > recal_cut[:, None]
            out[view]["recalibrated"][source] = np.einsum(
                "ij,ij->i", weights.astype(np.int32), recal_hits.astype(np.int32),
                dtype=np.int64,
            ) / len(ids)
    return out



def fused_draws(sem, temp, groups, calibration, counts, cal_weights):
    """Rescale both experts from explicitly replicated calibration videos."""
    def load(ids, view):
        return np.array([[sem[view][i],temp[view][i]] for i in ids])
    ref = load(calibration,'clean')
    centers = np.empty((len(cal_weights),2))
    scales = np.empty_like(centers)
    cuts = np.empty(len(centers))
    for i,w in enumerate(cal_weights):
        videos = ref.repeat(w,axis=0)
        centers[i],scales[i] = videos.mean(0),videos.std(0).clip(min=1e-6)
        decisions = ((videos-centers[i])/scales[i]).mean(1)
        cuts[i] = np.partition(decisions,-51)[-51]
    mean, sd = ref.mean(0),ref.std(0).clip(min=1e-6)
    fixed = np.sort(((ref-mean)/sd).mean(1))[-51]
    pred, reps = {},{}
    for v in ('clean','crf32'):
        pred[v] = {}
        reps[v] = {'frozen':{},'recalibrated':{}}
        for source,ids in groups.items():
            x = load(ids,v)
            scores = ((x-mean)/sd).mean(1)
            pred[v].update(zip(ids,scores))
            reps[v]['frozen'][source] = counts[source][:,scores>fixed].sum(1)/len(ids)
            out = np.empty(len(cuts))
            for start in range(0,len(cuts),128):
                sl = slice(start,start+128)
                z = (x[:,0]-centers[sl,0,None])/scales[sl,0,None]
                z += (x[:,1]-centers[sl,1,None])/scales[sl,1,None]
                out[sl] = (counts[source][sl]*(z/2>cuts[sl,None])).mean(1)
            reps[v]['recalibrated'][source] = out
    pred['clean'].update(zip(calibration,((ref-mean)/sd).mean(1)))
    return pred,reps


def formulas(name):
    if name=='factor1':
        return {
            'D17_count-rate':{'D17_count':1,'D17_rate':-1},
            'D17_trace-count':{'D17_trace':1,'D17_count':-1},
            'D17-D5_trace':{'D17_trace':1,'D5_trace':-1},
            'D5-Z5_trace':{'D5_trace':1,'Z5_trace':-1},
            'D17-Z17_trace':{'D17_trace':1,'Z17_trace':-1},
            'carry_by_precision_trace':{'D5_trace':1,'Z5_trace':-1,'D17_trace':-1,'Z17_trace':1},
            'D17-F_trace':{'D17_trace':1,'F_trace':-1}}
    if name=='align1':
        d,f = [{arm+'_RPX':1,**{arm+'_shift'+str(k):-1/3 for k in range(3)}} for arm in ['D17','F']]
        return {'D17_RPX-shift':d,'F_RPX-shift':f,
                'interaction_shift':{**d,**{k:-v for k,v in f.items()}}}
    top = 'D_trace_rare'
    refs = ['Z_trace_rare','F_trace_rare','D_count_uniform','D_count_rare']
    if name=='fusion':
        refs.append('semantic')
    return {top+'-'+k:{top:1,k:-1} for k in refs}


def series(doc,rows,data,name):
    def load(k):
        return json.loads((doc/(k+'.json')).read_bytes())
    mix = name=='fusion'
    code = 'robust1' if name in ('fusion','temporal') else name
    cfg = load(code[:-1])
    reference = load(code+'/'+(name if code=='robust1' else 'estimates'))
    saved = load('balance1/'+('fused' if mix else 'summary')) if code=='robust1' else load(code+'/summary')
    arr = data['balance1' if code=='robust1' else code]
    groups, cal = _eval_ids(rows, data['semantic']['clean'],data['semantic']['crf32'],
                            DEFAULT_DEV_SPLIT,HELD_SOURCES)
    reps = cfg['resamples']
    counts,weights = bootstrap_design(groups,cal,rows,reps,cfg['rng'])
    comp = formulas(name)
    models = sorted(set().union(*(set(x) for x in comp.values())))
    result = {}
    errors = []
    def check(a,b):
        errors.extend(np.atleast_1d(np.abs(np.asarray(a)-b)))
    for key in models:
        book = data['semantic'] if key=='semantic' else {
            v:dict(zip(arr[i],arr[key+'_'+v],strict=True)) for v,i in [('clean','ids'),('crf32','cids')]}
        if not (set(book['clean'])==set(rows) and set(book['crf32'])==set(data['semantic']['crf32'])):
            raise ValueError('Mismatch in score identities')
        if mix and key!='semantic':
            book,draws = fused_draws(data['semantic'],book,groups,cal,counts,weights)
        else:
            draws = _bootstrap_arm(book,groups,cal,counts,weights,51)
        cells = []
        for v in ('clean','crf32'):
            report = _cell_metrics(book[v],groups,cal,book['clean'],HELD_SOURCES,51,None,rows)
            for a,b in [('macro_recall_held9','recall'),('macro_auc_held9','auc'),('fpr','fpr'),
                        ('macro_equal_5pct_fpr_recall','eq'),('fpr_rank11_diagnostic','fpr1'),
                        ('macro_recall_rank11_diagnostic','recall1')]:
                check(report[a],saved[key][v][b])
            points = [report['fpr']]+[report['sources'][i]['recall'] for i in HELD_SOURCES]
            cells.append(np.array([[np.r_[p,draws[v][mode][src]] for src,p in zip(groups,points)]
                                   for mode in ('frozen','recalibrated')]))
        result[key] = np.array(cells)
    checks = len(errors)
    for tag,terms in comp.items():
        clean,crf = sum(w*result[k] for k,w in terms.items())
        for v,x in [('clean',clean),('crf32',crf),('crf32_minus_clean',crf-clean)]:
            ref = reference[tag][v]
            for i,src in enumerate(HELD_SOURCES,1):
                check(x[0,i,0],ref['recall']['source'][src])
                check(np.delete(x[0,1:,0],i-1).mean(),ref['recall']['without_source'][src])
            for metric,y in [('fpr',x[:,0,:]),('recall',x[:,1:,:].mean(1))]:
                check(y[0,0],ref[metric]['point'])
                for mode,z in zip(('frozen','recalibrated'),y):
                    check(np.quantile(z[1:],[.025,.975]),ref[metric][mode])
    if not np.isfinite(errors).all() or max(errors)>1e-12:
        raise ValueError((name,'disagreement',max(errors),int(np.argmax(errors))))
    return dict(verified=True,contrasts=list(comp),models=models,metric_values=checks,
                paired_values=len(errors)-checks,max_abs=float(max(errors)),resamples=reps,rng=cfg['rng'])


def run(doc,rows,data):
    return {k:series(doc,rows,data,k) for k in ('factor1','align1','temporal','fusion')}
