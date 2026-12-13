#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
export AR1_RUN_ID=${AR1_RUN_ID:-ar1_codec_pair_v1}
run=runs/snn_ab_20261213_v1/mech_a/$AR1_RUN_ID
snap=$run/snapshot
cfg=$snap/research/records/2026-12-04-snn-propagation/mechanism-a/AR1_CONFIG_20261213.json
code=$snap/research-code/snn_mast_baseline
helper=runs/snn_ab_20261213_v1/tools/snn_ab_shared.py
py=/root/miniconda3/bin/python
stage=$1
case "$stage" in pilot|full) ;; *) exit 2 ;; esac
exec 8>"$run/queue.lock"
flock -n 8
exit_log=$run/$stage.exit
if [[ -e "$exit_log" ]]; then
  [[ $(awk '{print $2}' "$exit_log") == 0 ]]
  exit
fi
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$exit_log.tmp"; mv "$exit_log.tmp" "$exit_log"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
a3="$code/mechanism_a/ar1_run.py"
gpu() {
  "$py" "$helper" gpu-exec -- "$py" -u "$a3" "$cfg" "$@"
}
test "$(sha256sum "$helper" | cut -d' ' -f1)" = d9d4840c9435da6302e7c5583993308415adee8da988745e63f1cb312effc4db
"$py" -u "$a3" "$cfg" native "$stage"
if [[ "$stage" == pilot ]]; then
  gpu features pilot
  for arm in i1d1 i1d0 i0d1 i0d0; do gpu score pilot --seed 101 --arm "$arm"; done
  "$py" -u "$a3" "$cfg" admit pilot
else
  for (( offset=0; offset<981; offset+=48 )); do
    gpu features full --offset "$offset" --limit 48
  done
  for seed in 101 103 107 109 113 127 131 137 139 149 151 157 163 167; do
    for arm in i1d1 i1d0 i0d1 i0d0; do
      gpu score full --seed "$seed" --arm "$arm"
    done
  done
fi
