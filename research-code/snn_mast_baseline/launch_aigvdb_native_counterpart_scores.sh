#!/usr/bin/env bash
set -euo pipefail

project_root="$(pwd)"
run_root="$project_root/runs/r016_temporal_20261210/aigvdb_native_holdout_v1"
python="/root/miniconda3/bin/python"
code_root="$run_root/code/785f7a2"
export PYTHONPATH="$code_root:$project_root/runs/r016_training_20261201/code"
training_directory="${1:-training}"
counterpart_directory="${2:-cross_density}"

for train_density in dense sparse; do
    test_density="sparse"
    [[ "$train_density" == "sparse" ]] && test_density="dense"
    for seed in 17 29 43; do
        for arm in i0d0 i0d1 i1d0 i1d1 statistics semantic; do
            weights="$run_root/${training_directory}/${train_density}/seed${seed}/${arm}.pt"
            output="$run_root/${counterpart_directory}/${train_density}/seed${seed}/${arm}.jsonl"
            mkdir -p "$(dirname "$output")"
            (
                exec 9<>"$project_root/runs/r016_training_20261201/gpu.lock"
                flock 9
                "$python" -u "$code_root/score_native_density_counterpart.py" \
                    "$run_root/cache/${test_density}.pt" "$weights" "$output" --arm "$arm" --device cuda
            )
        done
    done
done
