#!/usr/bin/env bash
set -euo pipefail

run=runs/r016_training_20261201
code="$run/code"
py=/root/miniconda3/bin/python
weights=cache/xclip-base-patch16-d6184e3
arms=(i0d0 i0d1 i1d0 i1d1 ann_reference)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec 9>"$run/gpu.lock"
flock -n 9
status() {
    printf '%s %s\n' "$(date -Iseconds)" "$*" | tee -a "$run/stages.log"
}
trap 'status "FAILED at line $LINENO"' ERR

n2="$run/n2"
n3="$run/n3"
status "N2 caching normalized 455 clips"
"$py" -u "$code/run.py" cache "$n2/manifest.jsonl" "$n2/features.pt" \
    --checkpoint "$weights" --device cuda --decode-workers 4 --cache-batch-size 4 --threads 1

status "N2 training five arms with seed 17"
"$py" -u "$code/run.py" train "$n2/features.pt" "$n2/seed17" \
    --device cuda --seed 17 --epochs 10 --batch-size 8 --alpha 0.05 --arms "${arms[@]}"
"$py" "$code/evaluate.py" "$n2"/seed17/*.jsonl >"$n2/metrics.json"

status "N2 scoring the frozen CaDet reference"
mkdir "$n2/cadet"
runs/prelim_p3_p7_20261125/venv/bin/python -u "$code/cadet_clean.py" "$n2/manifest.jsonl" "$n2/cadet"
"$py" "$code/evaluate.py" --evaluation-only "$n2"/cadet/*.jsonl >"$n2/cadet_metrics.json"
status "N2 complete"

status "N3 caching the expanded GenVideo manifest"
"$py" -u "$code/run.py" cache "$n3/manifest.jsonl" "$n3/features.pt" \
    --checkpoint "$weights" --device cuda --decode-workers 4 --cache-batch-size 4 --threads 1
for seed in 17 29 43 59 71; do
    status "N3 training five arms with seed $seed"
    "$py" -u "$code/run.py" train "$n3/features.pt" "$n3/seed$seed" \
        --device cuda --seed "$seed" --epochs 10 --batch-size 8 --accumulation-steps 8 \
        --alpha 0.05 --arms "${arms[@]}"
    "$py" "$code/evaluate.py" "$n3"/seed"$seed"/*.jsonl >"$n3/seed"$seed"_metrics.json"
done
status "N3 complete"
