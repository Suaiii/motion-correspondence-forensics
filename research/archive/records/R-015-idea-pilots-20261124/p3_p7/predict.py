import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import sys,json,hashlib,time,fcntl,gc
from pathlib import Path
import torch,numpy as np,timm
R=Path('/root/autodl-tmp/cvpr27');O=R/'runs/prelim_p3_p7_20261125'
sys.path.insert(0,str(O/'vendor/vae-rhythm-main'))
import vae_rhythm.cadet.models as models
# Same timm architecture, explicit immutable local pretrained weights.
def local_dino(pretrained=True):
 return timm.create_model(models.TIMM_ID,pretrained=pretrained,num_classes=0,pretrained_cfg_overlay={'file':str(R/'models/dinov3_vitl16/model.safetensors'),'hf_hub_id':None})
models.dinov3=local_dino
from vae_rhythm.cadet.detector import CaDet
lock=open(R/'runs/prelim_gpu.lock','w');fcntl.flock(lock,fcntl.LOCK_EX)
torch.set_num_threads(8)
rows=[json.loads(p.read_text()) for p in sorted((O/'media').rglob('receipt.json'))]
rows.sort(key=lambda r:(r['condition']!='original',r['condition'],r['generator'],r['video_id']))
if os.environ.get('CONDITION'):rows=[r for r in rows if r['condition'] in os.environ['CONDITION'].split(',')]
assert rows
out=O/'predictions.jsonl';done=set()
if out.exists():done={(x['seed'],x['cache']) for x in map(json.loads,out.open())}
with out.open('a') as f:
 for seed in ([int(os.environ['SEED'])] if os.environ.get('SEED') else range(3)):
  model=CaDet(str(R/f'models/cadet/seed{seed}'))
  for row in rows:
   if (seed,row['cache']) in done:continue
   t=time.monotonic();scores=model.score_frames(np.load(row['cache']))
   assert all(np.isfinite(v) for v in scores.values())
   f.write(json.dumps(dict(row,seed=seed,scores=scores,seconds=time.monotonic()-t))+'\n');f.flush()
   print(seed,row['generator'],row['condition'],scores['score'],flush=True)
  del model;gc.collect();torch.cuda.empty_cache()
