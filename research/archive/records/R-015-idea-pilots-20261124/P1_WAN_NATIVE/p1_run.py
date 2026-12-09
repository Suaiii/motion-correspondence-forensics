import os
os.environ['HF_HUB_OFFLINE']='1'
import csv,json,hashlib,subprocess,time,sys
from pathlib import Path
from fractions import Fraction
import numpy as np,torch
from diffusers import AutoencoderKLWan
R=Path('/root/autodl-tmp/cvpr27'); O=R/'runs/p1_wan_native_20261125';O.mkdir(exist_ok=True)
def sha(p):return hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,default=str))
def encode(path,x,fps):
 subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x.shape[2]}x{x.shape[1]}','-r',str(fps),'-i','pipe:0','-an','-c:v','ffv1','-level','3','-pix_fmt','gbrp',str(path)],input=x.tobytes(),check=True)
 # lossless verification
 raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
 assert raw==x.tobytes()
rows=[r for r in csv.DictReader((R/'runs/g2_prep_20261124/anchors.csv').open()) if r['eligibility_status']=='eligible'];assert len(rows)==24
write(O/'PREDICTIONS.json',{'frozen_before_outputs':True,'prediction':'Wan V increases C4 and Ppk relative to same-source O; phase peak near4; not assumed universal','unit':'source_group','n':24,'independent_review':'pending','frames':'center consecutive native49; no fps resampling','spatial':'aspect-preserving downscale shortside cap720 then center crop multiple8; no upscale','V':'posterior mode bf16; untiled720 OOM recorded; tiling enabled with sensitivity check; quantize uint8 round; O identical spatial and FFV1 sham','scan':'official K24W13 cap720; cap480 sensitivity separate','interval':'paired source bootstrap2000, seed20261125','finals':'excluded'})
sel=rows[:1] if sys.argv[1]=='one' else rows
vae=AutoencoderKLWan.from_pretrained(R/'models/wan21_t2v_1.3b',subfolder='vae',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda').eval();vae.requires_grad_(False);vae.enable_tiling();vae.enable_slicing()
torch.set_num_threads(8)
for row in sel:
 d=O/row['anchor_id'];d.mkdir(exist_ok=True)
 if (d/'RECEIPT.json').exists():continue
 src=R/row['media_path'];assert sha(src)==row['media_sha256']
 p=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_frames','-of','json',str(src)]));st=p['streams'][0];fs=p['frames'];pts=[int(f['pts'] if 'pts' in f else f['pkt_pts']) for f in fs];assert len(pts)>=49 and all(a<b for a,b in zip(pts,pts[1:]))
 start=(len(pts)-49)//2;ids=list(range(start,start+49));delta={pts[i+1]-pts[i] for i in ids[:-1]};assert len(delta)==1,'VFR requires explicit container timing implementation'
 fps=1/(Fraction(next(iter(delta)))*Fraction(st['time_base']));w,h=st['width'],st['height'];s=min(1,720/min(w,h));sw=int(w*s)//2*2;sh=int(h*s)//2*2;nw=sw//8*8;nh=sh//8*8
 raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(src),'-vf',f'trim=start_frame={start}:end_frame={start+49},scale={sw}:{sh}:flags=area,crop={nw}:{nh}','-vsync','0','-f','rawvideo','-pix_fmt','rgb24','pipe:1']);x=np.frombuffer(raw,np.uint8).reshape(49,nh,nw,3).copy()
 encode(d/'O.mkv',x,fps)
 t=torch.from_numpy(x).permute(3,0,1,2).unsqueeze(0).to('cuda',torch.bfloat16)/127.5-1
 torch.cuda.reset_peak_memory_stats();ts=time.monotonic()
 with torch.inference_mode():
  z=vae.encode(t).latent_dist.mode();y=vae.decode(z).sample
 assert y.shape==t.shape and torch.isfinite(y).all()
 v=((y.clamp(-1,1)+1)*127.5).round().byte()[0].permute(1,2,3,0).cpu().numpy();encode(d/'V.mkv',v,fps)
 rec={'anchor_id':row['anchor_id'],'source_group':row['split_group_id'],'source':str(src),'source_sha256':sha(src),'indices':ids,'native_pts':[pts[i] for i in ids],'time_base':st['time_base'],'fps':str(fps),'shape':list(x.shape),'seconds':time.monotonic()-ts,'peak_bytes':torch.cuda.max_memory_allocated(),'O':str(d/'O.mkv'),'V':str(d/'V.mkv'),'O_sha256':sha(d/'O.mkv'),'V_sha256':sha(d/'V.mkv'),'lossless_roundtrip_verified':True,'torch':torch.__version__,'vae_config':dict(vae.config)};write(d/'RECEIPT.json',rec);print(row['anchor_id'],rec['seconds'],rec['peak_bytes'],flush=True)
 del t,z,y;torch.cuda.empty_cache()
with (O/'pairs.jsonl').open('w') as f:
 for row in rows:
  p=O/row['anchor_id']/'RECEIPT.json'
  if p.exists():f.write(json.dumps(json.loads(p.read_text()))+'\n')
