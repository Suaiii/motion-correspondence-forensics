#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
r=runs/snn_ab_20261213_v1/mech_a/ma_20261213_v1
x=$r/analysis-dd4a459
out=$r/stats-final-dd4a459
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$r/stats-final.exit.tmp"; mv "$r/stats-final.exit.tmp" "$r/stats-final.exit"' EXIT
exec 8>"$r/stats-final.lock"
flock -n 8
list='101 103 107 109 113 127 131 137 139 149 151 157 163 167'
while :; do
  missing=()
  for s in $list; do if [ ! -s "$r/seed$s/queue.json" ]; then missing+=("$s"); fi; done
  if [ "${#missing[@]}" -eq 0 ]; then break; fi
  pid=$(cat "$r/stage-remaining.pid")
  if ! ps -p "$pid" -o args= | grep -q 'launch_pairs.py.*remaining'; then printf 'Queue no longer live; missing: %s\n' "${missing[*]}" >&2; exit 3; fi
  sleep 8
done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/root/miniconda3/bin/python -u "$x/research-code/snn_mast_baseline/mechanism_a/analyze.py" "$x/research/records/2026-12-04-snn-propagation/mechanism-a/CONFIG_20261213.json" e05ab81d7272eda012d8928c0cf3fa90e19fc34b "$out"
