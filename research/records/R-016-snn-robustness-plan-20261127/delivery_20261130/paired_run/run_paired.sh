#!/usr/bin/env bash
set -euo pipefail
py=/root/miniconda3/bin/python
src=research-code/snn_mast_baseline
out=runs/snn_mast_baseline_20261130
weights=cache/xclip-base-patch16-d6184e3
while [ "$(stat -c '%s' "$weights/model.safetensors")" -lt 779789644 ]; do sleep 10; done
printf '%s  %s\n' b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e "$weights/model.safetensors" | sha256sum -c -
"$py" -u "$src/run.py" cache "$out/paired_manifest.jsonl" "$out/features.pt" --checkpoint "$weights" --device cuda
for seed in 2025 2026 2027; do
  "$py" -u "$src/run.py" train "$out/features.pt" "$out/seed$seed" --epochs 10 --seed "$seed" --device cuda --arms i0d0 i0d1 i1d0 i1d1 ann_reference
  "$py" "$src/evaluate.py" "$out/seed$seed/"*.jsonl > "$out/seed$seed/metrics.json"
done
printf 'COMPLETE\n'
