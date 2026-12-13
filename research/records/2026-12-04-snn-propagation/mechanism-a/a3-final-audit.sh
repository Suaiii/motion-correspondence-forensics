#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
run=runs/snn_ab_20261213_v1/mech_a/ma_integration_996_v1
code=$run/recovery-control/research-code/snn_mast_baseline/mechanism_a
cfg=$run/snapshot/research/records/2026-12-04-snn-propagation/mechanism-a/A3_CONFIG_20261213.json
out=$run/final-audit
py=/root/miniconda3/bin/python
exec 8>"$out/audit.lock"
flock -n 8
trap 'rc=$?; printf "%s %s\n" "$(date -Is)" "$rc" > "$out/exit.tmp"; mv "$out/exit.tmp" "$out/exit"' EXIT
while [[ ! -s "$run/recovery-supervisor.exit" ]]; do
  pid=$(cat "$run/recovery-supervisor.pid")
  ps -p "$pid" -o args= | grep -q 'a3-recover.sh' || { echo 'A3 recovery supervisor no longer live'; exit 3; }
  sleep 20
done
read -r _ stage rc < "$run/recovery-supervisor.exit"
[[ "$stage" == complete && "$rc" == 0 ]]
export PYTHONPATH="$code" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$py" -u "$out/a3_verify.py" "$cfg" "$run/final-summary.json" "$out/statistics-audit.json" --csv "$out/by-seed.csv"
sha256sum "$run/final-summary.json" "$out/statistics-audit.json" "$out/by-seed.csv"
