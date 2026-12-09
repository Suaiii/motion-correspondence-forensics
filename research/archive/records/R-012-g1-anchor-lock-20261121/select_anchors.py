#!/usr/bin/env python3
"""G1 first-batch anchor selection (frozen 2026-11-21, before any detector score).

Stdlib only. Runs on the server from /root/autodl-tmp/cvpr27.
Inputs are read-only; outputs go to the directory given by --out.

Frozen rules (see PROTOCOL.md in the same record):
  pool      : Vript rows of real_provenance_overlay with QC_eligible and join_status=correct
  scope     : YouTube categories containing Film & Animation or Gaming -> out_of_scope (not fake)
  label     : upload_date < 20220101 required for first batch (pre-AIGC-video era);
              later uploads -> pending_label_evidence
  input     : native PTS span >= 3.0 s, width >= 832, height >= 480 (from overlay/v1 manifest ffprobe)
  lineage   : any visual-screen candidate pair or exact-RGB group touching the channel -> pending_lineage
  group     : split_group_id = vriptch:<channel_id>; one anchor per group
  order     : category round-robin (categories sorted by name); channels by sha256(SALT|channel_id);
              clip within channel by sha256(SALT|clip_id)
"""
import argparse, csv, hashlib, json, os
from fractions import Fraction

SALT = "G1-20261121"
OUT_OF_SCOPE = {"Film & Animation", "Gaming"}
LABEL_CUTOFF = "20220101"
MIN_SPAN = Fraction(3, 1)
MIN_W, MIN_H = 832, 480
N_FIRST = 24

ROOT = "runs/v1_acceptance_20261009/data_audit"
OVERLAY = f"{ROOT}/real_provenance_v1/delivery/real_provenance_overlay.jsonl"
VRIPT = f"{ROOT}/real_provenance_v1/upstream/vript_long.json"
PAIRS = f"{ROOT}/visual_lineage_screen_v1/candidate_pairs.jsonl"
RGBGRP = f"{ROOT}/visual_lineage_screen_v1/exact_RGB_groups.jsonl"
SELQ = f"{ROOT}/visual_lineage_screen_v1/selection.jsonl"
MANIFEST = "data/video_evidence_v1/v1_manifest.jsonl"


def h(s):
    return hashlib.sha256(f"{SALT}|{s}".encode()).hexdigest()


def sha_file(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    inputs = {p: sha_file(p) for p in (OVERLAY, VRIPT, PAIRS, RGBGRP, MANIFEST) if os.path.exists(p)}
    vript = json.load(open(VRIPT))
    man = {}
    for line in open(MANIFEST):
        r = json.loads(line)
        if r.get("variant") == "clean" and r.get("label") == "real":
            man[r["sha256"]] = r.get("ffprobe", {})

    # visual-screen index -> key, to flag lineage-touched SHAs
    touched = set()
    if os.path.exists(PAIRS):
        for line in open(PAIRS):
            r = json.loads(line)
            for k in (r["left_key"], r["right_key"]):
                touched.add(k.split(":", 1)[1])
    rgb_idx = set()
    if os.path.exists(RGBGRP):
        for line in open(RGBGRP):
            r = json.loads(line)
            if r.get("distinct_videos", 0) >= 2 and not r.get("low_information_group_not_ancestry"):
                rgb_idx.update(o[0] for o in r["occurrences"])
    if rgb_idx and os.path.exists(SELQ):
        for i, line in enumerate(open(SELQ)):
            if i in rgb_idx:
                r = json.loads(line)
                k = r.get("key") or r.get("sha256") or ""
                touched.add(k.split(":", 1)[-1])

    rows = []
    for line in open(OVERLAY):
        r = json.loads(line)
        if r.get("source_cohort") != "Vript":
            continue
        sid = r["raw_source_id"]
        v = vript.get(sid) or {}
        ff = man.get(r["existing_sha256"], {})
        tb = Fraction(r["current_native_time_base"]) if r.get("current_native_time_base") else None
        span = Fraction(r["current_native_PTS_span_rational"]) if r.get("current_native_PTS_span_rational") else None
        cats = v.get("categories") or []
        rec = {
            "asset_id": r["asset_id"], "sha256": r["existing_sha256"],
            "relative_path": r["existing_relative_path"], "source_video_id": sid,
            "clip_id": r["clip_id"], "channel_id": v.get("channel_id"),
            "categories": "|".join(cats), "primary_category": cats[0] if cats else "",
            "upload_date": v.get("upload_date") or "", "license": v.get("license") or "",
            "clip_start": r["clip_bounds"]["source_start_seconds"],
            "clip_end": r["clip_bounds"]["source_end_seconds"],
            "time_base": r.get("current_native_time_base"), "frame_count": r.get("current_native_frame_count"),
            "span_s": float(span) if span is not None else None,
            "width": ff.get("width"), "height": ff.get("height"), "codec": ff.get("codec_name"),
            "previous_exposure_role": r.get("previous_exposure_role"),
            "qc": r.get("QC_eligible"), "join": r.get("join_status"),
        }
        if not (r.get("QC_eligible") and r.get("join_status") == "correct"):
            rec["status"], rec["reason"] = "exclude_for_method", "QC_or_join_not_passed"
        elif not rec["channel_id"]:
            rec["status"], rec["reason"] = "pending", "no_channel_id_in_official_index"
        elif set(cats) & OUT_OF_SCOPE:
            rec["status"], rec["reason"] = "out_of_scope", "production_category_" + "|".join(sorted(set(cats) & OUT_OF_SCOPE))
        elif not rec["upload_date"] or rec["upload_date"] >= LABEL_CUTOFF:
            rec["status"], rec["reason"] = "pending", "upload_date_not_before_2022"
        elif span is None or span < MIN_SPAN:
            rec["status"], rec["reason"] = "exclude_for_method", "native_span_below_3s"
        elif not ff.get("width") or ff["width"] < MIN_W or ff["height"] < MIN_H:
            rec["status"], rec["reason"] = "exclude_for_method", "resolution_below_832x480_or_unknown"
        elif rec["sha256"] in touched:
            rec["status"], rec["reason"] = "pending", "visual_lineage_candidate_unresolved"
        else:
            rec["status"], rec["reason"] = "candidate", ""
        rec["split_group_id"] = f"vriptch:{rec['channel_id']}" if rec["channel_id"] else f"vriptsrc:{sid}"
        rows.append(rec)

    # a channel with any lineage-pending clip is held back entirely (conservative)
    held = {r["split_group_id"] for r in rows if r["reason"] == "visual_lineage_candidate_unresolved"}
    for r in rows:
        if r["status"] == "candidate" and r["split_group_id"] in held:
            r["status"], r["reason"] = "pending", "group_has_unresolved_visual_lineage"

    # per-group pick, then category round-robin in hash order
    groups = {}
    for r in rows:
        if r["status"] == "candidate":
            groups.setdefault(r["split_group_id"], []).append(r)
    picks = {g: min(v, key=lambda x: h(x["clip_id"])) for g, v in groups.items()}
    bycat = {}
    for g, r in picks.items():
        bycat.setdefault(r["primary_category"], []).append(r)
    for c in bycat:
        bycat[c].sort(key=lambda x: h(x["channel_id"]))
    order, cats = [], sorted(bycat)
    while any(bycat[c] for c in cats):
        for c in cats:
            if bycat[c]:
                order.append(bycat[c].pop(0))
    for i, r in enumerate(order):
        r["selection_rank"] = i + 1
        r["batch"] = "first24" if i < N_FIRST else ("explore100" if i < N_FIRST + 100 else "reserve")

    fields = list(rows[0].keys()) + ["selection_rank", "batch"]
    with open(os.path.join(a.out, "vript_candidate_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x.get("selection_rank") or 10**9, x["asset_id"])):
            w.writerow(r)
    summary = {
        "salt": SALT, "inputs_sha256": inputs, "rows": len(rows),
        "status_counts": {}, "reason_counts": {},
        "candidate_groups": len(picks), "ordered_groups": len(order),
        "first24_categories": {},
    }
    for r in rows:
        summary["status_counts"][r["status"]] = summary["status_counts"].get(r["status"], 0) + 1
        summary["reason_counts"][r["reason"] or "-"] = summary["reason_counts"].get(r["reason"] or "-", 0) + 1
    for r in order[:N_FIRST]:
        summary["first24_categories"][r["primary_category"]] = summary["first24_categories"].get(r["primary_category"], 0) + 1
    json.dump(summary, open(os.path.join(a.out, "selection_summary.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
