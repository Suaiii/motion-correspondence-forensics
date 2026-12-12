#!/bin/bash
set -eu
cd '/root/autodl-tmp/cvpr27'
run='runs/r016_overnight_20261213_v1'
commit='b93bc9c9f586c5c77b8130c71cd42936be39ec18'
base='incoming/r016_overnight_20261213_v1-b93bc9c9f586c5c77b8130c71cd42936be39ec18'
py=/root/miniconda3/bin/python
cfg=$base/research/records/2026-12-04-snn-propagation/OVERNIGHT_TRAIN_CONFIG_20261213.json
src=$base/research-code/snn_mast_baseline
exec 9>"$run/launch.lock"
flock -n 9
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$run/launcher.exit.tmp"; mv "$run/launcher.exit.tmp" "$run/launcher.exit"' EXIT
if [ ! -s "$run/preflight/admission.json" ]; then
  for c in torch triton interrupt resume; do
    if [ "$c" = interrupt ] && [ -s "$run/preflight/resumed/latest.pt" ]; then continue; fi
    "$py" -u "$src/p08_overnight.py" smoke "$cfg" "$commit" --smoke-case "$c"
  done
  "$py" -u "$src/p08_overnight_preflight.py" "$cfg" "$commit"
fi
"$py" -u "$src/p08_overnight.py" queue "$cfg" "$commit"
