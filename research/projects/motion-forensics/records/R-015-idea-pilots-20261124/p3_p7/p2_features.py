import os
os.environ['HF_HUB_OFFLINE']='1'
import torch,numpy as np,timm,json,time,hashlib,subprocess
from pathlib import Path
from PIL import Image
from torchvision.transforms import functional as F
R=Path('/root/autodl-tmp/cvpr27');D=R/'runs/p1_wan_native_20261125/G1-A001';torch.set_num_threads(8)
m=timm.create_model('vit_large_patch16_dinov3.lvd1689m',pretrained=True,num_classes=0,pretrained_cfg_overlay={'file':str(R/'models/dinov3_vitl16/model.safetensors'),'hf_hub_id':None}).eval().to('cuda')
t=time.monotonic();torch.cuda.reset_peak_memory_stats();receipt={'backbone':'base DINOv3 no adapters','weights_sha256':hashlib.file_digest(open(R/'models/dinov3_vitl16/model.safetensors','rb'),'sha256').hexdigest(),'spatial':'center square crop, PIL bicubic resize224, float32 ImageNet mean/std; NO JPEG','timm':timm.__version__,'dtype':'fp32'}
import fcntl
lock=open(R/'runs/prelim_gpu.lock','w');fcntl.flock(lock,fcntl.LOCK_EX)
ROOT=R/'runs/prelim_p2_native_20261125'
for result in sorted(ROOT.glob('G1-*/*/result.json')):
 info=json.loads(result.read_text());D=result.parent
 for k,path in [('V',info['matched_V']),('P',info['output'])]:
  dest=D/(k+'_p2_baseDINOv3.npy')
  if dest.exists():continue
  p=Path(path);raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']);H,W=info.get('shape',[49,720,1280])[1:3] if 'shape' in info else (None,None)
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',str(p)]))['streams'][0];H,W=probe['height'],probe['width'];a=np.frombuffer(raw,np.uint8).reshape(49,H,W,3);s=min(H,W);inputs=[]
  for x in a:
   im=Image.fromarray(x[(H-s)//2:(H+s)//2,(W-s)//2:(W+s)//2]).resize((224,224),Image.Resampling.BICUBIC);inputs.append(F.normalize(F.to_tensor(im),[.485,.456,.406],[.229,.224,.225]))
  x=torch.stack(inputs);z=[]
  with torch.inference_mode():
   for batch in x.split(4):z.append(m(batch.to('cuda')).cpu())
  z=torch.cat(z).numpy();assert z.shape==(49,1024) and np.isfinite(z).all();np.save(dest,z)
  rec=dict(receipt,input_file_sha256=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest(),feature_sha256=hashlib.file_digest(open(dest,'rb'),'sha256').hexdigest(),shape=list(z.shape));(D/(k+'_FEATURE_RECEIPT.json')).write_text(json.dumps(rec,indent=2));print(D,k,flush=True)
