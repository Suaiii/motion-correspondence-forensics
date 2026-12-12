#!/bin/bash
set -u
cd '/root/autodl-tmp/cvpr27'
run=runs/r016_overnight_assay_20261213_v1
trun=runs/r016_overnight_20261213_v1
src='incoming/r016_overnight_analysis_20261213-17ad289441ecaa6befbe7382f5695bcec2fd232f/research-code/snn_mast_baseline'
acfg='incoming/r016_overnight_analysis_20261213-17ad289441ecaa6befbe7382f5695bcec2fd232f/research/records/2026-12-04-snn-propagation/OVERNIGHT_ASSAY_CONFIG_20261213.json'
tcfg='incoming/r016_overnight_analysis_20261213-17ad289441ecaa6befbe7382f5695bcec2fd232f/research/records/2026-12-04-snn-propagation/OVERNIGHT_TRAIN_CONFIG_20261213.json'
py=/root/miniconda3/bin/python
exec 9>"$run/analysis.lock"
flock -n 9 || exit 1
case "$1" in
  features) "$py" -u "$src/r016_overnight_features.py" extract "$acfg" 'eef2eddd8942ef27100777b05ec9472247c5e663' --cohorts seed_replication;;
  lif) "$py" -u "$src/r016_overnight_lif.py" "$acfg" 'eef2eddd8942ef27100777b05ec9472247c5e663' '17ad289441ecaa6befbe7382f5695bcec2fd232f';;
  clean|micro) "$py" -u "$src/r016_overnight_analysis.py" "$tcfg" "$acfg" 'b93bc9c9f586c5c77b8130c71cd42936be39ec18' '17ad289441ecaa6befbe7382f5695bcec2fd232f' --mode "$1" --output "$run/$1-summary.json";;
  *) exit 2;;
esac
