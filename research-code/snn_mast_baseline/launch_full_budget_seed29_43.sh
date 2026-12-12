#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27/runs/r016_temporal_20261210
d=independent_long_seeds29_43_v1
old=../r016_training_20261201
export PYTHONPATH="$PWD/independent_long_seed17_v1:$PWD/$old/code:$PWD/attribution_v2:$PWD/archived_factorial_v1" OPENBLAS_NUM_THREADS=2
py=/root/miniconda3/bin/python
ln -sfn ../independent_long_seed17_v1/seed17 "$d/seed17"
for seed in 29 43; do
    mkdir -p "$d/seed$seed"
    ln -sfn ../../reference_3060_v1/seed17/statistics.jsonl "$d/seed$seed/statistics.jsonl"
    for arm in continuous atan scaled; do
        folder="$d/seed$seed/$arm"
        (
            exec 9<>"$old/gpu.lock"
            flock 9
            printf '%s seed=%s arm=%s\n' "$(date -Iseconds)" "$seed" "$arm"
            "$py" -u "independent_long_seed17_v1/train_temporal.py" "$old/n3/features.pt" "$folder" --seed "$seed" --epochs 10 --max-updates 3060 --arms "$arm"
        )
        ln -sfn "$arm/$arm.jsonl" "$d/seed$seed/$arm.jsonl"
        "$py" "$old/code/evaluate.py" --evaluation-only "$folder/$arm.jsonl" > "$folder/metrics.tmp"
        mv "$folder/metrics.tmp" "$folder/metrics.json"
    done
done
"$py" "independent_long_seed17_v1/paired_head_auc.py" "$d" "$d/paired.tmp" --seeds 17 29 43
mv "$d/paired.tmp" "$d/paired.json"
