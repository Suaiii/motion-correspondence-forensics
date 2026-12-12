#!/usr/bin/env bash
set -euo pipefail

project_root="$(pwd)"
run_root="$project_root/runs/r016_temporal_20261210/aigvdb_native_holdout_v1"
python="/root/miniconda3/bin/python"
code_root="$run_root/code/e55e886"
export PYTHONPATH="$code_root:$project_root/runs/r016_training_20261201/code"

for density in dense sparse; do
    for seed in 17 29 43; do
        output="$run_root/training_full3060/${density}/seed${seed}"
        (
            exec 9<>"$project_root/runs/r016_training_20261201/gpu.lock"
            flock 9
            "$python" -u "$code_root/train_temporal.py" \
                "$run_root/cache/${density}.pt" "$output" \
                --arms i0d0 i0d1 i1d0 i1d1 statistics semantic \
                --seed "$seed" --epochs 10 --max-updates 3060 \
                --train-repeats-per-epoch 17 --device cuda --lr 0.0001 \
                --scale 2.0 --readout ema
        )
    done
done
