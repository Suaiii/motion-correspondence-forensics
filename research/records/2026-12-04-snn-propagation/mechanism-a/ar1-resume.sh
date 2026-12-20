#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
export AR1_RUN_ID=ar1_codec_pair_v4
run=runs/snn_ab_20261213_v1/mech_a/$AR1_RUN_ID
snap=$run/snapshot
rec=$snap/research/records/2026-12-04-snn-propagation/mechanism-a
cfg=$rec/AR1_CONFIG_20261213.json
contract=$rec/AR1_V3_INTERRUPTION_20261214.json
code=$snap/research-code/snn_mast_baseline
ar1=$code/mechanism_a
helper=runs/snn_ab_20261213_v1/tools/snn_ab_shared.py
py=/root/miniconda3/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

exec 8>"$run/queue.lock"
flock -n 8
test "$(sha256sum "$helper" | cut -d' ' -f1)" = d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db
test "$(sha256sum "$cfg" | cut -d' ' -f1)" = 8312eaa753948a48c4d7123f6a17794bd9cc396bc502429e546b2c16ec67547f

# Each finished stage is immutable. A subsequent launch preserves failed attempt receipts.
attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$"
stage() {
  local result=$1 log=$2
  shift 2
  if [[ -s "$result" && $(awk '{print $2}' "$result") == 0 ]]; then
    return
  fi
  if [[ -e "$result" ]]; then
    mv "$result" "$result.$attempt"
  fi
  (
    trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$result.tmp"; mv "$result.tmp" "$result"' EXIT
    printf '\n=== %s %s ===\n' "$attempt" "$*"
    "$@"
  ) >> "$log" 2>&1
}

check_space() {
  "$py" -c 'import shutil, sys; sys.exit("Disk floor reached. Stop and report.") if shutil.disk_usage(sys.argv[1]).free < 17179869184 else None' "$run"
}

gpu() {
  check_space
  "$py" -u "$helper" gpu-exec -- "$py" -u "$ar1/ar1_run.py" "$cfg" "$@"
}

first_group() {
  "$py" -u "$ar1/ar1_run.py" "$cfg" native recovery
  if [[ ! -s "$run/features-recovery.json" ]]; then
    gpu features recovery
  fi
  for arm in i1d1 i1d0 i0d1 i0d0; do
    if [[ ! -s "$run/score-recovery/101-$arm.json" ]]; then
      gpu score recovery --seed 101 --arm "$arm"
    fi
  done
  "$py" -u "$ar1/ar1_recover.py" admit-first "$cfg" "$contract"
}

full() {
  "$py" -u "$ar1/ar1_run.py" "$cfg" native full
  for (( offset=0; offset<981; offset+=48 )); do
    if [[ ! -s "$run/features-full-$offset.json" ]]; then
      gpu features full --offset "$offset" --limit 48
    fi
  done
  for seed in 101 103 107 109 113 127 131 137 139 149 151 157 163 167; do
    for arm in i1d1 i1d0 i0d1 i0d0; do
      if [[ ! -s "$run/score-full/$seed-$arm.json" ]]; then
        gpu score full --seed "$seed" --arm "$arm"
      fi
    done
  done
}

diagnostics() {
  if [[ ! -s "$analysis/operating-points.json" ]]; then
    "$py" -u "$ar1/ar1_stats.py" "$cfg" "$analysis/operating-points.json"
  fi
  for seed in 101 103 107; do
    for arm in i1d1 i1d0 i0d1 i0d0; do
      if [[ ! -s "$run/diagnostic-scores/$seed-$arm.json" ]]; then
        gpu score full --seed "$seed" --arm "$arm" --diagnostics-only
      fi
    done
  done
  "$py" -u "$ar1/ar1_diagnostics.py" "$cfg" "$analysis/layers-and-support.json"
}

analysis=$run/diagnostic-control
independent=$run/independent-operating
final=$run/final-receipt
for dir in "$analysis" "$independent" "$final"; do
  mkdir -p "$dir"
  if [[ ! -e "$dir/commit.txt" ]]; then
    cp "$run/commit.txt" "$dir/commit.txt"
  fi
  cmp "$dir/commit.txt" "$run/commit.txt"
done
printf '%s\n' "$$" > "$run/recovery.pid"
stage "$run/reuse.exit" "$run/reuse.log" "$py" -u "$ar1/ar1_recover.py" reuse "$cfg" "$contract"
stage "$run/recovery.exit" "$run/recovery.log" first_group
stage "$run/full.exit" "$run/full.log" full
stage "$analysis/exit" "$analysis/launcher.log" diagnostics
stage "$independent/exit" "$independent/launcher.log" "$py" -u "$ar1/ar1_verify.py" \
  "$cfg" "$analysis/operating-points.json" "$independent/result.json"
stage "$final/exit" "$final/launcher.log" "$py" -u "$ar1/ar1_receipts.py" "$cfg" "$final/result.json"
