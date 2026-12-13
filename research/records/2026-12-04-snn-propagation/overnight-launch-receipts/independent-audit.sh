#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/cvpr27
train=runs/r016_overnight_20261213_v1
assay=runs/r016_overnight_assay_20261213_v1
code=b93bc9c9f586c5c77b8130c71cd42936be39ec18
snapshot=incoming/r016_overnight_analysis_20261213-17ad289441ecaa6befbe7382f5695bcec2fd232f
src=incoming/r016_overnight_independent_audit_20261213-ee02671
records=$snapshot/research/records/2026-12-04-snn-propagation
tcfg=$records/OVERNIGHT_TRAIN_CONFIG_20261213.json
acfg=$records/OVERNIGHT_ASSAY_CONFIG_20261213.json
out=$assay/independent_audit_ee02671
py=/root/miniconda3/bin/python
export PYTHONPATH="$snapshot/research-code/snn_mast_baseline${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"

verify() {
  local name=$1 verifier=$2
  shift 2
  if [ -s "$out/$name.json" ]; then return; fi
  local tmp
  tmp=$(mktemp "$out/$name.XXXXXX")
  "$py" "$src/verify_r016_overnight_$verifier.py" "$@" > "$tmp"
  mv "$tmp" "$out/$name.json"
}

case "${1-}" in
  train)
    read -r _ exit_code < "$train/launcher.exit"
    test "$exit_code" = 0
    verify training training "$tcfg" "$code"
    verify clean_metrics clean_metrics "$tcfg" "$code" --require-full
    ;;
  seed_replication)
    verify seed_replication cohorts "$acfg" --features seed_replication
    ;;
  old_pilot|old_holdout|lif_confirmation)
    verify "$1-features" cohorts "$acfg" --features "$1"
    verify "$1-lif" lif "$acfg" --stage "$1"
    ;;
  *) printf 'Usage: %s {train|seed_replication|old_pilot|old_holdout|lif_confirmation}\n' "$0" >&2; exit 2;;
esac
