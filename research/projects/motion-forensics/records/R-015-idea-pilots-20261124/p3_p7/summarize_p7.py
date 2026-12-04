import json
from pathlib import Path
import numpy as np
O=Path('/root/autodl-tmp/cvpr27/runs/prelim_p3_p7_20261125')
rows=list(map(json.loads,(O/'p7_window4over3.jsonl').open()));lookup={(r['generator'],r['source_video_id'],r['condition']):r for r in rows};metrics=['spatial_residual_centroid','temporal_residual_centroid_per_frame','temporal_residual_centroid_hz','second_difference_rms','second_difference_rms_per_second2','curvature','trajectory_accel_per_frame2','trajectory_accel_per_second2'];out=[]
for arm,real in [('HunyuanVideo','real'),('Wan2.1_same_vae','real'),('paired_V','paired_O')]:
 for condition in sorted({r['condition'] for r in rows}):
  for metric in metrics:
   ids=sorted({r['source_video_id'] for r in rows if r['generator']==arm})
   paired=[];undefined=0
   for sid in ids:
    keys=[(real,sid,'original'),(arm,sid,'original'),(real,sid,condition),(arm,sid,condition)]
    if not all(k in lookup for k in keys):continue
    vals=[lookup[k].get('p7',{}).get(metric) for k in keys]
    if any(v is None or not np.isfinite(v) for v in vals):undefined+=1;continue
    paired.append(vals)
   if not paired:continue
   a=np.array(paired);gap=(a[:,1]-a[:,0]).mean();drift=(a[:,2]-a[:,0]).mean();rng=np.random.default_rng(0);gs=[];ds=[]
   for _ in range(2000):
    b=a[rng.integers(len(a),size=len(a))];gs.append((b[:,1]-b[:,0]).mean());ds.append((b[:,2]-b[:,0]).mean())
   out.append(dict(generator=arm,condition=condition,metric=metric,sources=len(a),undefined_sources=undefined,baseline_gap=float(gap),real_drift=float(drift),drift_ratio=float(drift/gap) if abs(gap)>1e-8 else None,gap_ci95=np.quantile(gs,[.025,.975]).tolist(),real_drift_ci95=np.quantile(ds,[.025,.975]).tolist(),gap_ci_crosses_zero=bool(np.quantile(gs,.025)<=0<=np.quantile(gs,.975)),ratio_direction_unstable=bool(np.quantile(gs,.025)<=0<=np.quantile(gs,.975)),ratio_interpretation='undefined when abs(gap)<=1e-8; ratio has no CI; inspect raw gap CI and effective sources'))
(O/'P7_WINDOW_SUMMARY.json').write_text(json.dumps(dict(window='closed[0,4/3]seconds native PTS',whole_video='descriptive only, unequal length confounded',MAST_failure_claim=False,results=out),indent=2))
