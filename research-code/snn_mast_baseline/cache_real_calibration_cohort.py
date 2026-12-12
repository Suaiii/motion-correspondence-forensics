"""Extract the pinned seven-channel feature contract for one real calibration cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
from pathlib import Path

import torch

from features import MODEL_ID, REVISION, decode, encode, load_backbone
from run import digest


FEATURES = ("residual", "video", "trajectory")


def decode_row(row):
    path = Path(row["path"]).resolve(strict=True)
    media_hash = digest(path)
    if media_hash != row["expected_sha256"]:
        raise ValueError(f"source file hash mismatch: {row['sample_id']}")
    pixels, timestamps = decode(path, match_three_fps=True)
    if len(timestamps) != 8 or len(set(timestamps)) != 4:
        raise ValueError(f"unexpected 3 fps repeated-frame contract: {row['sample_id']}")
    if row["ancestor_id"] != f"youtube:{row['source_video_id']}":
        raise ValueError(f"source-ID ancestor mismatch: {row['sample_id']}")
    row["path"] = str(path)
    row["video_sha256"] = media_hash
    row["pts_seconds"] = timestamps
    row["repeated_frames"] = 4
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--cache-batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.receipt.exists():
        raise FileExistsError("calibration cache output already exists")

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if not rows or any(row["split"] != "calibration" or row["label"] != 0 for row in rows):
        raise ValueError("expected a nonempty real-only calibration manifest")
    if len({row["ancestor_id"] for row in rows}) != len(rows):
        raise ValueError("calibration manifest must contain one clip per ancestor")
    if len({row["source_video_id"] for row in rows}) != len(rows):
        raise ValueError("calibration manifest must contain one clip per source video")
    if any(row["ancestor_id"] != f"youtube:{row['source_video_id']}" for row in rows):
        raise ValueError("calibration ancestor IDs must match their source video IDs")
    if any(row.get("sampling_policy") != "matched_3fps" for row in rows):
        raise ValueError("all calibration items must use the N3 matched 3 fps sampler")
    real_sources = {row["real_source"] for row in rows}
    if len(real_sources) != 1:
        raise ValueError("calibration cohort must contain exactly one real-data source")
    real_source, = real_sources

    torch.set_num_threads(args.threads)
    backbone = load_backbone(args.checkpoint, args.device)
    model_file = args.checkpoint / "model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(model_file)

    features = {key: [] for key in FEATURES}
    with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
        for start in range(0, len(rows), args.cache_batch_size * 8):
            chunk = rows[start:start + args.cache_batch_size * 8]
            decoded = pool.map(decode_row, chunk)
            for offset in range(0, len(chunk), args.cache_batch_size):
                pixels = torch.stack(list(islice(decoded, args.cache_batch_size))).to(args.device)
                output = encode(backbone, pixels)
                for key in FEATURES:
                    features[key].append(output[key].cpu())
                index = start + offset + len(pixels)
                if index // 100 != (index - len(pixels)) // 100 or index == len(rows):
                    print(f"cache {index}/{len(rows)}", flush=True)

    cached = {key: torch.cat(chunks) for key, chunks in features.items()}
    with args.output.open("xb") as stream:
        torch.save(dict(**cached, rows=rows, source=dict(
            checkpoint=str(args.checkpoint), revision=REVISION,
            weight_sha256=digest(model_file), model_id=MODEL_ID,
            manifest_sha256=digest(args.manifest),
        )), stream)
    receipt = dict(
        clips=len(rows),
        ancestors=len({row["ancestor_id"] for row in rows}),
        split="calibration",
        real_source=real_source,
        sampler="features.decode(match_three_fps=True)",
        selected_steps=8,
        unique_source_frames_per_clip=4,
        repeated_steps_per_clip=4,
        output_cache_sha256=digest(args.output),
        input_manifest_sha256=digest(args.manifest),
        xclip_revision=REVISION,
        xclip_weight_sha256=digest(model_file),
        device=args.device,
    )
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
