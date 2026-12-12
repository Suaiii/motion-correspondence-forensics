"""Build matched dense and sparse caches from source-disjoint AIGVDBench development rows."""

import argparse
from collections import Counter
from bisect import bisect_left
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from time import perf_counter

import av
import numpy as np
import torch

from audit_native_windows import audit, file_hash, read_jsonl
from features import encode, load_backbone
from run import audit_rows


def normalize(row, *, exact_grid=False):
    if exact_grid:
        pixels = interpolate_grid(row)
        return normalize_pixels(pixels)
    dense = row["dense_ordinals"]
    requested = set(dense)
    base = Fraction(row["stream"]["time_base"])
    expected_time = dict(zip(dense, (p * base for p in row["dense_pts"])))
    pixels = []
    with av.open(row["path"]) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in requested:
                if frame.pts is None or frame.pts * frame.time_base != expected_time[i]:
                    raise ValueError("independent decoder PTS differs from ffprobe audit")
                image = frame.to_ndarray(format="rgb24")
                height, width = image.shape[:2]
                edge = min(height, width)
                top, left = (height - edge) // 2, (width - edge) // 2
                pixels.append(image[top:top + edge, left:left + edge])
            if i == dense[-1]:
                break
    return normalize_pixels(pixels)


def interpolate_grid(row, *, native_trace=None):
    """Synthesize each 8 Hz target at its exact physical time from native brackets."""
    timestamps, frames = [], []
    step = Fraction(1, 8)
    with av.open(row['path']) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('missing native presentation timestamp')
            timestamp = frame.pts * frame.time_base
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError('non-increasing interpolation timestamps')
            image = frame.to_ndarray(format='rgb24')
            if native_trace is not None:
                native_trace(timestamp, image)
            height, width = image.shape[:2]
            edge = min(height, width)
            top, left = (height - edge) // 2, (width - edge) // 2
            frames.append(image[top:top + edge, left:left + edge])
            timestamps.append(timestamp)
            if timestamp - timestamps[0] >= 7 * step:
                break
    if not timestamps or timestamps[-1] - timestamps[0] < 7 * step:
        raise ValueError('incomplete coverage of the exact 8 Hz grid')
    if timestamps[0] != row['window_start_pts'] * Fraction(row['stream']['time_base']):
        raise ValueError('exact grid and native audit disagree on start time')
    pixels = []
    for i in range(8):
        target = timestamps[0] + i * step
        hi = bisect_left(timestamps, target)
        if timestamps[hi] == target:
            pixels.append(frames[hi])
        else:
            lo = hi - 1
            if frames[lo].shape != frames[hi].shape:
                raise ValueError('geometry changed between target brackets')
            fraction = float((target - timestamps[lo]) / (timestamps[hi] - timestamps[lo]))
            pixels.append(np.rint(frames[lo] * (1 - fraction) + frames[hi] * fraction).astype(np.uint8))
    return pixels


def normalize_pixels(pixels, *, profile=None):
    if len(pixels) != 8:
        raise ValueError("incomplete dense decode")
    side = pixels[0].shape[0]
    if any(image.shape != (side, side, 3) for image in pixels):
        raise ValueError("geometry changed among sampled frames")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-video_size", f"{side}x{side}", "-framerate", "8", "-i", "pipe:0",
               "-vf", "scale=224:224:flags=bicubic,setsar=1", "-filter_threads", "1",
               "-threads", "1", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-g", "1",
               "-pix_fmt", "yuv420p", "-f", "h264", "pipe:1"]
    started = perf_counter()
    coded = subprocess.run(command, input=np.stack(pixels).tobytes(), capture_output=True,
                           check=True, timeout=60).stdout
    encoded = perf_counter()
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-f", "h264", "-i", "pipe:0",
         "-filter_threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        input=coded, capture_output=True, check=True, timeout=60,
    ).stdout
    if profile is not None:
        profile.update(ffmpeg_encode=encoded-started, ffmpeg_decode=perf_counter()-encoded)
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(8, 224, 224, 3)
    if len({frame.tobytes() for frame in frames}) != 8:
        raise ValueError("duplicate content after common encode")
    return torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n2_manifest", type=Path)
    parser.add_argument("aig_receipt", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = read_jsonl(args.n2_manifest)
    audit_rows(rows)
    root = args.aig_receipt.parent.resolve()
    assets = {(x["sha256"], x["split_group_id"]): x for x in
              json.loads(args.aig_receipt.read_text())["files"]}
    args.output.mkdir(parents=True, exist_ok=False)
    backbone = load_backbone(str(args.checkpoint), args.device)
    started = perf_counter()
    variant_names = ("dense", "sparse")
    tensors = {variant: {feature: [] for feature in ("residual", "video", "trajectory")}
               for variant in variant_names}
    accepted = []
    with (args.output / "qualification.jsonl").open("x") as log:
        for i, row in enumerate(rows, 1):
            asset = assets[row["original_sha256"], row["ancestor_id"]]
            source = (root / asset["local_path"]).resolve(strict=True)
            if not source.is_relative_to(root):
                raise ValueError("receipt asset escapes root")
            detail = audit(dict(row, path=str(source), expected_sha256=asset["sha256"]))
            if detail["eligible"]:
                try:
                    dense = normalize(detail)
                except (ValueError, subprocess.SubprocessError) as e:
                    detail.update(eligible=False, normalization_error=str(e))
            if detail["eligible"]:
                sparse = dense[detail["sparse_repeat_map"]]
                with torch.inference_mode():
                    features = encode(backbone, torch.stack((dense, sparse)).to(args.device))
                for variant_i, variant in enumerate(variant_names):
                    for key, values in features.items():
                        tensors[variant][key].append(values[variant_i].cpu())
                accepted.append({k: detail[k] for k in ("sample_id", "ancestor_id", "split",
                                 "label", "condition", "real_source", "generator",
                                 "path", "expected_sha256")})
            log.write(json.dumps(detail) + "\n")
            if i % 25 == 0:
                print(i, len(accepted), round(perf_counter() - started, 1), flush=True)
    audit_rows(accepted)
    for variant in variant_names:
        torch.save(dict(rows=accepted, **{k: torch.stack(v) for k, v in tensors[variant].items()}),
                   args.output / f"{variant}.pt")
    summary = dict(n2_manifest_sha256=file_hash(args.n2_manifest),
                   receipt_sha256=file_hash(args.aig_receipt), examined=len(rows),
                   qualified=len(accepted), per_split=Counter(r["split"] for r in accepted),
                   dense_sha256=file_hash(args.output / "dense.pt"),
                   sparse_sha256=file_hash(args.output / "sparse.pt"),
                   elapsed_seconds=perf_counter() - started)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
