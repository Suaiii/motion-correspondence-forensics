import os,sys,json,time
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,'/root/autodl-tmp/cvpr27/runs/p1_vendor/vae-rhythm-main')
import numpy as np,torch
from pathlib import Path
from vae_rhythm.vaes import VAE,crop_to_multiple
from vae_rhythm.video import prepare,read_frames
from vae_rhythm.scan import scan_frames
from vae_rhythm.stats import frame_baseline_residual,residual_stats
R=Path('/root/autodl-tmp/cvpr27');out=R/'runs/p1_wan_native_20261125';v=VAE(source=str(R/'models/wan21_t2v_1.3b'),dtype='bf16');torch.set_num_threads(8);v.vae.enable_tiling();v.vae.enable_slicing()
for row in map(json.loads,(out/'pairs.jsonl').read_text().splitlines()):
 for kind in ['O','V']:
  d=out/row['anchor_id'];dest=d/(kind+'_scan720_tiled.npz')
  if dest.exists():continue
  prep=d/(kind+'_prepared720.mp4');prepare(row[kind],prep,short_side=720,portable=True)
  x=crop_to_multiple(read_frames(prep,num=36),8);t=time.monotonic();torch.cuda.reset_peak_memory_stats()
  try:e=scan_frames(v,x,K=24,W=13,batch=1)
  except Exception as exc:
   (d/(kind+'_scan720_tiled_FAILURE.json')).write_text(json.dumps({'error':repr(exc),'measurement_tiling':True}));raise
  r=frame_baseline_residual(e).mean(1)/e.mean();s=residual_stats(frame_baseline_residual(e),e.mean());np.savez(dest,E=e,r=r)
  s.update(seconds=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated(),measurement_tiling=True,generation_tiling=(kind=='V'),portable=True)
  (d/(kind+'_scan720_tiled.json')).write_text(json.dumps(s,indent=2));print(row['anchor_id'],kind,s['Ppk'],s['C4'],s['seconds'],flush=True)
