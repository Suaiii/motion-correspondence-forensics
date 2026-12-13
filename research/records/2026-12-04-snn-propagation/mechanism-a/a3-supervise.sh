#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
run=runs/snn_ab_20261213_v1/mech_a/ma_integration_996_v1
source=$run/snapshot/research-code/snn_mast_baseline/mechanism_a
cfg=$run/snapshot/research/records/2026-12-04-snn-propagation/mechanism-a/A3_CONFIG_20261213.json
py=/root/miniconda3/bin/python
commit=c79ff9da2ed6a56c3667162d945659cb49278ec1
stage=first
trap 'rc=$?; printf "%s %s %s\n" "$(date -Is)" "$stage" "$rc" > "$run/supervisor.exit.tmp"; mv "$run/supervisor.exit.tmp" "$run/supervisor.exit"' EXIT
exec 8>"$run/supervisor.lock"
flock -n 8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while [[ ! -s "$run/first.status" ]]; do
  pid=$(cat "$run/first.pid")
  ps -p "$pid" -o args= | grep -q 'a3_cohort.py.*a3_queue.py' || { echo 'First launcher exited without status'; exit 3; }
  sleep 15
done
stage=admission
PYTHONPATH="$source" "$py" "$run/control/a3_admit.py" "$cfg" "$commit"
cat "$run/first-admission.json"
stage=remaining
"$py" -u "$source/a3_queue.py" "$cfg" "$commit" remaining
stage=statistics
"$py" -u "$source/a3_stats.py" "$cfg" "$run/final-summary.json"
stage=complete
