"""Audit an eight-frame and four-frame development pair on one native time grid."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def hash_key(*values):
    return hashlib.sha256("|".join(map(str, values)).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def select_frames(pts, time_base):
    if not pts or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("missing or non-increasing native PTS")
    relative = [(point - pts[0]) * time_base for point in pts]
    if relative[-1] < 1:
        raise ValueError("less than one second of observed PTS")
    dense = [bisect_right(relative, Fraction(step, 8)) - 1 for step in range(8)]
    if len(set(dense)) != 8:
        raise ValueError("fewer than eight distinct PTS on the common 8 Hz grid")
    sparse = [dense[step // 2 * 2] for step in range(8)]
    return dense, sparse


def decoded_hashes(path, frames):
    expression = "+".join(f"eq(n\\,{frame})" for frame in frames)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-noautorotate", "-i", str(path),
               "-map", "0:v:0", "-an", "-filter_threads", "1", "-vf", f"select={expression}",
               "-vsync", "0", "-frames:v", str(len(frames)), "-c:v", "rawvideo",
               "-threads", "1", "-f", "framehash", "-hash", "sha256", "-"]
    lines = subprocess.check_output(command, text=True, timeout=60).splitlines()
    hashes = [line.split(",")[-1].strip() for line in lines if line and not line.startswith("#")]
    if len(hashes) != len(frames):
        raise ValueError("decoded frame count differs from ordinal selection")
    return hashes


def audit(row):
    path = Path(row["path"])
    result = dict(row)
    try:
        if file_hash(path) != row["expected_sha256"]:
            raise ValueError("source hash differs from the receipt")
        command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
                   "-read_intervals", "%+3", "-show_frames", "-show_streams",
                   "-show_entries",
                   "frame=pts,pkt_pts,width,height,pix_fmt:stream=codec_name,width,height,pix_fmt,"
                   "time_base,avg_frame_rate,sample_aspect_ratio:side_data=rotation",
                   "-of", "json", str(path)]
        probe = json.loads(subprocess.check_output(command, text=True, timeout=60))
        stream, = probe["streams"]
        result["stream"] = stream
        time_base = Fraction(stream["time_base"])
        if time_base <= 0:
            raise ValueError("invalid stream time base")
        frames = probe.get("frames")
        if frames is None:
            frames = [entry for entry in probe.get("packets_and_frames", [])
                      if entry.get("type") == "frame"]
        native_pts = [frame.get("pts", frame.get("pkt_pts")) for frame in frames]
        if not native_pts or any(value is None for value in native_pts):
            raise ValueError("missing source frame PTS")
        pts = [int(value) for value in native_pts]
        dense, sparse = select_frames(pts, time_base)
        geometry = {(frames[i]["width"], frames[i]["height"], frames[i]["pix_fmt"]) for i in dense}
        if len(geometry) != 1:
            raise ValueError("geometry or pixel format changes inside the window")
        hashes = decoded_hashes(path, dense)
        if len(set(hashes)) != 8:
            raise ValueError("duplicate decoded content among eight selected frames")
        result.update(
            eligible=True,
            window_start_pts=pts[0],
            dense_ordinals=dense,
            sparse_ordinals=sparse,
            dense_pts=[pts[i] for i in dense],
            sparse_pts=[pts[i] for i in sparse],
            sparse_repeat_map=[step // 2 * 2 for step in range(8)],
            dense_decoded_sha256=hashes,
        )
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        result.update(eligible=False, reason=str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n3", type=Path, required=True)
    parser.add_argument("--aig-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=24)
    args = parser.parse_args()
    if args.per_source < 1:
        parser.error("--per-source must be positive")

    candidates = defaultdict(list)
    n3 = read_jsonl(args.n3)
    assignments = defaultdict(set)
    for row in n3:
        assignments[row["ancestor_id"]].add(row["split"])
        source = row["generator"] or row["real_source"]
        if source.lower() in {"pika", "kinetics400", "msrvtt"}:
            candidates[f"n3:{source}"].append(row)
    if any(len(splits) > 1 for splits in assignments.values()):
        raise ValueError("N3 manifest ancestor crosses splits")
    root = args.aig_receipt.parent.resolve(strict=True)
    files = json.loads(args.aig_receipt.read_text())["files"]
    for row in files:
        source = row["generator"]
        path = (root / row["local_path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("AIGVDBench receipt path escapes its data root")
        if source in {"real", "HunyuanVideo", "Wan2.1_same_vae"}:
            candidates[f"aig:{source}"].append(dict(
                path=str(path), label=int(source != "real"), sample_id=row["video_id"],
                ancestor_id=row["split_group_id"], split="previously_exposed_development_pool",
                expected_sha256=row["sha256"],
            ))
    selected = []
    for source, rows in sorted(candidates.items()):
        distinct = {}
        for row in sorted(rows, key=lambda item: hash_key("r016-native-v1", item["sample_id"])):
            distinct.setdefault(row["ancestor_id"], row)
        selected.extend(dict(row, source=source) for row in list(distinct.values())[:args.per_source])
    args.output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        audited = list(pool.map(audit, selected))
    totals = defaultdict(Counter)
    for row in audited:
        totals[row["source"]]["eligible" if row["eligible"] else "ineligible"] += 1
    with (args.output / "windows.jsonl").open("x") as handle:
        for row in audited:
            handle.write(json.dumps(row) + "\n")
    summary = dict(by_source=totals, n3_split_ancestor_overlap=0,
                   window_seconds=1, dense_hz=8, sparse_hz=4, per_source=args.per_source,
                   selected=len(selected), eligible=sum(row["eligible"] for row in audited),
                   n3_manifest_sha256=file_hash(args.n3), aig_receipt_sha256=file_hash(args.aig_receipt))
    rendered = json.dumps(summary, indent=2) + "\n"
    (args.output / "summary.json").write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
