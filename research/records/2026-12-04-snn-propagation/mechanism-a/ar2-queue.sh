#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
run=runs/snn_ab_20261213_v1/mech_a/ar2_transfer_codec_v1
trainer=runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1/frozen-trainer
code=$run/snapshot/research-code/snn_mast_baseline/mechanism_a
helper=runs/snn_ab_20261213_v1/tools/snn_ab_shared.py
py=/root/miniconda3/bin/python
export PYTHONPATH="$trainer" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
exec 8>"$run/queue.lock"
flock -n 8
test "$(sha256sum "$helper" | cut -d' ' -f1)" = d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db
test ! -e "$run/queue.exit"
echo "$$" > "$run/queue.pid"
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$run/queue.exit.tmp"; mv "$run/queue.exit.tmp" "$run/queue.exit"' EXIT
stage() {
    local name=$1
    shift
    (
        trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$run/$name.exit.tmp"; mv "$run/$name.exit.tmp" "$run/$name.exit"' EXIT
        printf '%s\n' "$(date -Is)"
        "$@"
    ) > "$run/$name.log" 2>&1
}
mkdir "$run/models" "$run/logs"
score_seed() {
    local seed=$1 src arm file rc
    for src in H W; do
        for arm in i1d1 i1d0; do
            file=$run/logs/$seed-$src-$arm
            "$py" -u "$helper" gpu-exec -- "$py" -u "$code/ar2_replay.py" "$seed" "$src" "$arm" > "$file.log" 2>&1 || {
                rc=$?
                printf "%s %s\n" "$(date -Is)" "$rc" > "$file.exit"
                return "$rc"
            }
            printf "%s 0\n" "$(date -Is)" > "$file.exit"
        done
    done
}
pilot() {
    score_seed 101
    "$py" -u "$code/ar2_replay.py" --pilot
}
remaining() {
    for seed in 103 107 109 113 127 131 137 139 149 151 157 163 167; do
        score_seed "$seed"
    done
}
stage inputs "$py" -u "$code/ar2_data.py"
stage pilot pilot
stage full remaining
stage statistics "$py" -u "$code/ar2_stats.py"
stage independent "$py" -u "$code/ar2_verify.py"
