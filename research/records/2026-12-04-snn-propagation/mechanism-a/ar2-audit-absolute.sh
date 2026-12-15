#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27

run=runs/snn_ab_20261213_v1/mech_a/ar2_transfer_codec_v1
out=$run/independent-absolute
source=$run/audit-source/ar2_verify_absolute.py
audit_commit=$(cat "$run/audit-source/commit.txt")
trainer=runs/snn_ab_20261213_v1/opt_b/b4_cross_render_v1/frozen-trainer
code=$run/snapshot/research-code/snn_mast_baseline/mechanism_a
py=/root/miniconda3/bin/python

for stage in inputs pilot full statistics independent queue; do
    test "$(awk '{print $2}' "$run/$stage.exit")" = 0
done

mkdir -p "$out"
exec 8>"$out/queue.lock"
flock -n 8
test -s "$source"
export PYTHONPATH="$trainer:$code"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
printf '%s\n' "$$" > "$out/pid"
printf '%s\n' "$audit_commit" > "$out/commit.txt"
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$out/exit.tmp"; mv "$out/exit.tmp" "$out/exit"' EXIT

if [ ! -s "$run/independent-absolute.json" ]; then
    "$py" -u "$source"
fi
cp "$run/independent-absolute.json" "$out/independent-absolute.json"
sha256sum "$source" "$out/independent-absolute.json"
