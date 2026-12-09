import os
os.environ['HF_HUB_OFFLINE']='1'
import torch,numpy as np,timm,json,time,hashlib,subprocess
from pathlib import Path
from PIL import Image
from torchvision.transforms import functional as F
R=Path('/root/autodl-tmp/cvpr27');D=R/'runs/p1_wan_native_20261125/G1-A001';torch.set_num_threads(8)
m=timm.create_model('vit_large_patch16_dinov3.lvd1689m',pretrained=True,num_classes=0,pretrained_cfg_overlay={'file':str(R/'models/dinov3_vitl16/model.safetensors'),'hf_hub_id':None}).eval().to('cuda')
t=time.monotonic();torch.cuda.reset_peak_memory_stats();receipt={'backbone':'base DINOv3 no adapters','weights_sha256':hashlib.file_digest(open(R/'models/dinov3_vitl16/model.safetensors','rb'),'sha256').hexdigest(),'spatial':'center square crop, PIL bicubic resize224, float32 ImageNet mean/std; NO JPEG','timm':timm.__version__,'dtype':'fp32'}
for info in map(json.loads,(D.parent/'pairs.jsonl').read_text().splitlines()):
 D=R/'runs/p1_wan_native_20261125'/info['anchor_id']
 for k in ['O','V']:
  p=D/(k+'.mkv');info=json.loads((D/'RECEIPT.json').read_text());T,H,W,C=info['shape'];raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']);a=np.frombuffer(raw,np.uint8).reshape(T,H,W,C);s=min(H,W);inputs=[]
  for x in a:
   im=Image.fromarray(x[(H-s)//2:(H+s)//2,(W-s)//2:(W+s)//2]).resize((224,224),Image.Resampling.BICUBIC);inputs.append(F.normalize(F.to_tensor(im),[.485,.456,.406],[.229,.224,.225]))
  x=torch.stack(inputs);np.save(D/(k+'_p5_input224.npy'),x.numpy());z=[]
  with torch.inference_mode():
   for batch in x.split(4):z.append(m(batch.to('cuda')).cpu())
  z=torch.cat(z).numpy();assert z.shape==(49,1024) and np.isfinite(z).all();np.save(D/(k+'_p5_baseDINOv3.npy'),z)
  receipt[k]={'input_sha256':hashlib.file_digest(open(D/(k+'_p5_input224.npy'),'rb'),'sha256').hexdigest(),'shape':list(z.shape)}
 receipt.update(seconds=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated());(D/'P5_FEATURE_SMOKE.json').write_text(json.dumps(receipt,indent=2));print(info['anchor_id'],flush=True)
