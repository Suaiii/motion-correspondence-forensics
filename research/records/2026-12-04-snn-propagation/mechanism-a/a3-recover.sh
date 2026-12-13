#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
run=runs/snn_ab_20261213_v1/mech_a/ma_integration_996_v1
original=$run/snapshot
overlay=$run/recovery-control
cfg=$original/research/records/2026-12-04-snn-propagation/mechanism-a/A3_CONFIG_20261213.json
code=$overlay/research-code/snn_mast_baseline/mechanism_a
py=/root/miniconda3/bin/python
commit=c79ff9da2ed6a56c3667162d945659cb49278ec1
stage=first
trap 'rc=$?; printf "%s %s %s\n" "$(date -Is)" "$stage" "$rc" > "$run/recovery-supervisor.exit.tmp"; mv "$run/recovery-supervisor.exit.tmp" "$run/recovery-supervisor.exit"' EXIT
exec 8>"$run/supervisor.lock"
flock -n 8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cmp "$code/a3_kernel.py" "$original/research-code/snn_mast_baseline/mechanism_a/a3_kernel.py"
"$py" -u "$code/a3_queue.py" "$cfg" "$commit" first || { rc=$?; echo "$rc" > "$run/first-recovery.status"; exit "$rc"; }
printf '0\n' > "$run/first-recovery.status"
stage=admission
"$py" "$code/a3_admit.py" "$cfg" "$commit"
cat "$run/first-admission.json"
stage=remaining
"$py" -u "$code/a3_queue.py" "$cfg" "$commit" remaining
stage=statistics
"$py" -u "$code/a3_stats.py" "$cfg" "$run/final-summary.json"
stage=complete
