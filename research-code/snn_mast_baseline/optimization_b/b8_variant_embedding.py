"""Encode B8 synthetic stress-control inputs with frozen X-CLIP only."""

from pathlib import Path
import hashlib
import json
import sys
import time

import torch

ROOT = Path("/root/autodl-tmp/cvpr27")
B8_ROOT = ROOT / "runs/snn_ab_20261213_v1/opt_b/b8_screen_replay_v1"
RUN = B8_ROOT / "attempt-03"
PUBLIC = ROOT / "runs/snn_ab_20261213_v1/tools/snn_ab_shared.py"
PUBLIC_SHA = "d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db"
XCLIP = ROOT / "cache/xclip-base-patch16-d6184e3"
XCLIP_SHA = "b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e"
FEATURES = ROOT / "research-code/snn_mast_baseline/features.py"
FEATURES_SHA = "5feffed13ea8a1f5505fc25c71488edd74cd95d1962f11d71e62924568c0a641"
sys.path.insert(0, str(ROOT / "research-code/snn_mast_baseline"))


def sha(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def worker(batch_path, manifest_path):
    from features import encode, load_backbone

    started = time.monotonic()
    manifest = json.loads(Path(manifest_path).read_text())
    if (sha(PUBLIC) != PUBLIC_SHA or sha(XCLIP / "model.safetensors") != XCLIP_SHA
            or sha(FEATURES) != FEATURES_SHA):
        raise ValueError("B8 public helper, feature code, or X-CLIP source hash mismatch")
    clips = torch.load(batch_path, map_location="cpu", weights_only=True)
    if clips.dtype != torch.float32 or clips.ndim != 5 or clips.shape[1:] != (8, 3, 224, 224):
        raise ValueError("B8 variant input must be FP32 [N,8,3,224,224]")
    if len(clips) != len(manifest["opaque_target_ids"]):
        raise ValueError("B8 variant IDs and clips differ in length")
    backbone = load_backbone(XCLIP, "cuda")
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        output = encode(backbone, clips.cuda())
    torch.cuda.synchronize()
    vectors = output["video"].detach().cpu().contiguous()
    if vectors.dtype != torch.float32 or not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite B8 X-CLIP video embeddings")
    result = {
        "status": "encoded",
        "opaque_target_ids": manifest["opaque_target_ids"],
        "vectors": vectors.tolist(),
        "vector_sha256": sha_tensor(vectors),
        "xclip_sha256": sha(XCLIP / "model.safetensors"),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "wall_seconds": time.monotonic() - started,
        "detector_scores_computed": False,
        "weights_updated": False,
    }
    out = Path(manifest_path).with_name(Path(manifest_path).stem + "-vectors.json")
    out.write_text(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
    print(json.dumps({key: result[key] for key in
                      ("status", "peak_gpu_bytes", "wall_seconds", "detector_scores_computed")}))


def sha_tensor(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--locked":
        worker(sys.argv[2], sys.argv[3])
        return
    if len(sys.argv) != 3:
        raise SystemExit("usage: b8_variant_embedding.py <batch.pt> <manifest.json>")
    if sha(PUBLIC) != PUBLIC_SHA or sha(FEATURES) != FEATURES_SHA:
        raise ValueError("Public GPU helper SHA mismatch")
    subprocess = __import__("subprocess")
    subprocess.run([
        sys.executable, str(PUBLIC), "gpu-exec", "--",
        sys.executable, __file__, "--locked", sys.argv[1], sys.argv[2],
    ], check=True)


if __name__ == "__main__":
    main()
