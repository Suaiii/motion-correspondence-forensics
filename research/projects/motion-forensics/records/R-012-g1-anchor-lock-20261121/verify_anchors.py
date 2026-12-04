#!/usr/bin/env python3
"""Per-anchor media verification for the first-24 batch (read-only on media).

For each anchor: recompute file SHA256, read every video frame's integer PTS and the stream
time_base with ffprobe, run a full ffmpeg decode to null, and write three review frames
(first / middle / last) as small JPEGs for human label review.
"""
import csv, hashlib, json, os, subprocess, sys
from fractions import Fraction

TABLE, MEDIA_ROOT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


RANKS = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None  # replacement draws, frozen order
rows = [r for r in csv.DictReader(open(TABLE))
        if (r.get("selection_rank") in RANKS if RANKS else r.get("batch") == "first24")]
out = []
for r in rows:
    p = os.path.join(MEDIA_ROOT, r["relative_path"])
    d = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rc, so, se = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                      "stream=codec_name,width,height,time_base,r_frame_rate,avg_frame_rate,nb_frames:frame=pkt_pts,best_effort_timestamp",
                      "-of", "json", p])
    j = json.loads(so)
    st = j["streams"][0]
    # ffprobe 4.4 reports pkt_pts (renamed pts in 5.x); best_effort_timestamp only as fallback
    pts = [f.get("pts", f.get("pkt_pts", f.get("best_effort_timestamp"))) for f in j.get("frames", [])]
    tb = Fraction(st["time_base"])
    ok_pts = all(x is not None for x in pts)
    mono = ok_pts and all(b > a for a, b in zip(pts, pts[1:]))
    deltas = sorted({b - a for a, b in zip(pts, pts[1:])}) if ok_pts else []
    span = (pts[-1] - pts[0]) * tb if ok_pts and pts else None
    drc, _, dse = run(["ffmpeg", "-v", "error", "-xerror", "-i", p, "-map", "0:v:0", "-f", "null", "-"])
    n = len(pts)
    frames = {}
    for tag, idx in (("first", 0), ("mid", (n - 1) // 2), ("last", n - 1)):
        fp = os.path.join(OUT, "frames", f"{r['selection_rank'].zfill(2)}_{tag}.jpg")
        if not os.path.exists(fp): run(["ffmpeg", "-v", "error", "-y", "-i", p, "-vf", f"select=eq(n\\,{idx}),scale=480:-2",
             "-frames:v", "1", "-q:v", "4", fp])
        frames[tag] = {"index": idx, "pts": pts[idx] if ok_pts else None, "path": fp,
                       "exists": os.path.exists(fp)}
    out.append({
        "selection_rank": int(r["selection_rank"]), "clip_id": r["clip_id"], "relative_path": r["relative_path"],
        "sha256_expected": r["sha256"], "sha256_actual": d, "sha256_match": d == r["sha256"],
        "codec": st.get("codec_name"), "width": st.get("width"), "height": st.get("height"),
        "time_base": st["time_base"], "r_frame_rate": st.get("r_frame_rate"), "avg_frame_rate": st.get("avg_frame_rate"),
        "decoded_frames": n, "all_pts_present": ok_pts, "pts_strictly_increasing": mono,
        "pts_delta_set": deltas[:8], "pts_first": pts[0] if pts else None, "pts_last": pts[-1] if pts else None,
        "native_span_rational": str(span) if span is not None else None,
        "native_span_s": float(span) if span is not None else None,
        "full_decode_rc": drc, "full_decode_stderr": dse.strip()[:400], "review_frames": frames,
    })
    print(r["selection_rank"], r["clip_id"], d == r["sha256"], n, st["time_base"], mono, drc, flush=True)
json.dump(out, open(os.path.join(OUT, "media_receipts_replacements.json" if RANKS else "media_receipts.json"), "w"), indent=1)
