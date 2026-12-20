#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
export AR1_RUN_ID=ar1_codec_pair_v3
run=runs/snn_ab_20261213_v1/mech_a/$AR1_RUN_ID
code=$run/diagnostic-control/research-code/snn_mast_baseline
cfg=$run/snapshot/research/records/2026-12-04-snn-propagation/mechanism-a/AR1_CONFIG_20261213.json
helper=runs/snn_ab_20261213_v1/tools/snn_ab_shared.py
py=/root/miniconda3/bin/python
out=$run/diagnostic-control
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

exec 8>"$out/queue.lock"
flock -n 8
test ! -e "$out/exit"
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$out/exit.tmp"; mv "$out/exit.tmp" "$out/exit"' EXIT
test "$(sha256sum "$helper" | cut -d' ' -f1)" = d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db

while [[ ! -s "$run/full.exit" ]]; do
  pid=$(cat "$run/full.pid")
  ps -p "$pid" -o args= | grep -q 'ar1-queue.sh full' || { echo 'A-R1 full queue is no longer live'; exit 3; }
  sleep 30
done
read -r _ rc < "$run/full.exit"
[[ "$rc" == 0 ]]

"$py" -u "$code/mechanism_a/ar1_stats.py" "$cfg" "$out/operating-points.json"
for seed in 101 103 107; do
  for arm in i1d1 i1d0 i0d1 i0d0; do
    "$py" "$helper" gpu-exec -- "$py" -u "$code/mechanism_a/ar1_run.py" "$cfg" score full \
      --seed "$seed" --arm "$arm" --diagnostics-only
  done
done
"$py" -u "$code/mechanism_a/ar1_diagnostics.py" "$cfg" "$out/layers-and-support.json"
sha256sum "$out/operating-points.json" "$out/layers-and-support.json"
