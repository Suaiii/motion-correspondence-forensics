"""Score the frozen CaDet reference on an existing clean evaluation manifest."""
import argparse
import io
import json
import math
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image
import timm
import torch


def selected_frames(path):
    frames = []
    with av.open(path) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index == 16:
                break
            if index % 2 == 0:
                buffer = io.BytesIO()
                frame.to_image().save(buffer, "JPEG", quality=95)
                frames.append(np.asarray(Image.open(buffer).convert("RGB")))
    if len(frames) != 8 or any(frame.shape != (256, 256, 3) for frame in frames):
        raise ValueError(f"unexpected normalized frame sequence: {path}")
    return np.stack(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root / "runs/prelim_p3_p7_20261125/vendor/vae-rhythm-main"))
    from vae_rhythm.cadet import models
    from vae_rhythm.cadet.detector import CaDet

    def local_dino(pretrained=True):
        return timm.create_model(
            models.TIMM_ID, pretrained=pretrained, num_classes=0,
            pretrained_cfg_overlay={"file": str(root / "models/dinov3_vitl16/model.safetensors"),
                                    "hf_hub_id": None},
        )

    models.dinov3 = local_dino
    torch.set_num_threads(2)
    rows = [r for line in args.manifest.read_text().splitlines() if (r := json.loads(line))["split"] != "train"]
    clips = [selected_frames(r["path"]) for r in rows]
    for seed in (0, 1, 2):
        model = CaDet(str(root / f"models/cadet/seed{seed}"))
        scored = [dict(row, logit=model.score_frames(frames)["score"]) for row, frames in zip(rows, clips)]
        cal = sorted(row["logit"] for row in scored if row["split"] == "calibration")
        threshold = cal[math.ceil(0.95 * len(cal)) - 1]
        for row in scored:
            row.update(threshold=threshold, prediction=int(row["logit"] > threshold))
        with (args.output / f"cadet_seed{seed}.jsonl").open("x") as handle:
            for row in scored:
                handle.write(json.dumps(row) + "\n")
        del model
        torch.cuda.empty_cache()
        print(f"CaDet release seed {seed}: {len(scored)} calibration and evaluation predictions", flush=True)


if __name__ == "__main__":
    main()
