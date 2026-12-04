"""Create source-disjoint AIGVDBench positive-control inputs with a shared codec."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from run import audit_rows, digest

GROUPS = ("real", "HunyuanVideo", "Wan2.1_same_vae")
FILTER = ("fps=16:start_time=0,scale=256:256:force_original_aspect_ratio=increase:"
          "force_divisible_by=2:flags=bicubic,crop=256:256,setsar=1")


def prepare(item):
    row, source, split, root, output = item
    original = (root / row["local_path"]).resolve(strict=True)
    if not original.is_relative_to(root) or digest(original) != row["sha256"]:
        raise ValueError(f"invalid source media: {original}")
    group = row["generator"]
    path = output / group / f"{original.stem}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_threads", "1",
                    "-threads", "1", "-i", str(original), "-map", "0:v:0",
                    "-vf", FILTER, "-frames:v", "20", "-map_metadata", "-1", "-an",
                    "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                    "-pix_fmt", "yuv420p", "-g", "32", "-threads", "1", str(partial)], check=True)
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt",
                                     "-of", "json", str(partial)])
    stream, = json.loads(probe)["streams"]
    expected = dict(codec_name="h264", width=256, height=256, avg_frame_rate="16/1",
                    nb_frames="20", pix_fmt="yuv420p")
    if any(stream.get(k) != value for k, value in expected.items()):
        raise ValueError(f"unexpected normalized stream {stream}: {original}")
    os.replace(partial, path)
    return dict(sample_id=f"aigvdbench:{group}:{row['video_id']}", ancestor_id=source, split=split,
                path=str(path), label=int(group != "real"), condition="original",
                expected_sha256=digest(path), original_sha256=row["sha256"],
                real_source="AIGVDBench_real" if group == "real" else None,
                generator=None if group == "real" else group)


def main(output):
    root = Path("data/dev_test/aigvdbench").resolve()
    existing = Path("runs/snn_h3_20261128/responses.jsonl")
    exposed = {r.get("split_group_id") for line in existing.open() if (r := json.loads(line))}
    by_source = defaultdict(dict)
    for row in json.loads((root / "RECEIPT.json").read_text())["files"]:
        source = row["split_group_id"]
        if source not in exposed and row["generator"] in GROUPS:
            by_source[source].setdefault(row["video_id"], {})[row["generator"]] = row
    complete = {source: next(videos[vid] for vid in sorted(videos) if videos[vid].keys() == set(GROUPS))
                for source, videos in by_source.items()
                if any(group.keys() == set(GROUPS) for group in videos.values())}
    sources = sorted(complete, key=lambda s: hashlib.sha256(f"r016-clean-n2-v1|{s}".encode()).digest())
    if len(sources) != 175:
        raise ValueError(f"expected 175 complete new sources, got {len(sources)}")
    work = []
    for index, source in enumerate(sources):
        split = ("train" if index < 105 else "calibration" if index < 140 else "development_test")
        groups = ("real",) if split == "calibration" else GROUPS
        work.extend((complete[source][group], source, split, root, output / "media") for group in groups)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(prepare, work))
    audit_rows(rows)
    if len({r["expected_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate normalized video content")
    manifest = output / "manifest.jsonl"
    partial = manifest.with_suffix(".part")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows))
    partial.replace(manifest)
    print(json.dumps(dict(rows=len(rows), manifest_sha256=digest(manifest),
                          split_counts=dict(Counter(r["split"] for r in rows)))), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
