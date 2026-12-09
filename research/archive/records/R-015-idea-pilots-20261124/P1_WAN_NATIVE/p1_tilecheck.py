import os,sys,json
os.environ['HF_HUB_OFFLINE']='1';sys.path.insert(0,'/root/autodl-tmp/cvpr27/runs/p1_vendor/vae-rhythm-main')
import numpy as np,torch
from pathlib import Path
from vae_rhythm.vaes import VAE,to_tensor
from vae_rhythm.video import prepare,read_frames
from vae_rhythm.scan import scan_frames
from vae_rhythm.stats import frame_baseline_residual,residual_stats
R=Path('/root/autodl-tmp/cvpr27');d=R/'runs/p1_wan_native_20261125/G1-A001';prepare(d/'O.mkv',d/'tilecheck240.mp4',short_side=240,portable=True)
x=read_frames(d/'tilecheck240.mp4',num=36);x=x[:,:x.shape[1]//8*8,:x.shape[2]//8*8];v=VAE(source=str(R/'models/wan21_t2v_1.3b'));torch.set_num_threads(8)
a=v.roundtrip(to_tensor(x[:13])).cpu().numpy();e0=scan_frames(v,x);v.vae.enable_tiling();v.vae.tile_sample_min_height=128;v.vae.tile_sample_min_width=128;v.vae.tile_sample_stride_height=96;v.vae.tile_sample_stride_width=96
b=v.roundtrip(to_tensor(x[:13])).cpu().numpy();e1=scan_frames(v,x)
s0=residual_stats(frame_baseline_residual(e0),e0.mean());s1=residual_stats(frame_baseline_residual(e1),e1.mean());np.savez(d/'TILING_CHECK.npz',untiled_E=e0,tiled_E=e1)
(d/'TILING_CHECK.json').write_text(json.dumps({'scope':'forced128px tiling sensitivity at240, not equivalence certification of default720 tiles','pixel_MSE':float(((a-b)**2).mean()),'pixel_maxabs':float(abs(a-b).max()),'untiled':s0,'tiled':s1,'Ppk_delta':s1['Ppk']-s0['Ppk']},indent=2));print('tilecheck done',flush=True)
