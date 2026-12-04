"""Prepared P2 runner. Explicit --execute required; same native P1 O/V inputs."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import argparse,json,hashlib,time,fcntl,inspect
from pathlib import Path
import torch,numpy as np,av
from PIL import Image
from diffusers import WanVideoToVideoPipeline,AutoencoderKLWan,WanTransformer3DModel,FlowMatchEulerDiscreteScheduler
R=Path('/root/autodl-tmp/cvpr27');O=R/'runs/prelim_p2_native_20261125';M=R/'models/wan21_t2v_1.3b'
class NativeP(WanVideoToVideoPipeline):
 def prepare_latents(self,video=None,*a,**kw):
  if video is not None:
   video=video.to(dtype=self.vae.dtype)
   self.matched_input_cpu=video.detach().cpu()
  encoded=[]
  original_encode=self.vae.encode
  def record_encode(*args,**kwargs):
   out=original_encode(*args,**kwargs);encoded.append(out.latent_dist.mode().detach().cpu());return out
  self.vae.encode=record_encode
  try:out=super().prepare_latents(video,*a,**kw)
  finally:self.vae.encode=original_encode
  self.mode_latent_cpu=torch.cat(encoded,dim=0)
  return out
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--anchor',default='G1-A001');p.add_argument('--strength',type=float,choices=[.3,.5,.7],default=.5);args=p.parse_args()
rows=list(map(json.loads,(R/'runs/p1_wan_native_20261125/pairs.jsonl').open()));row=next(x for x in rows if x['anchor_id']==args.anchor)
assert row['shape'][0]==49 and row['shape'][1]%16==row['shape'][2]%16==0
contract=dict(anchor=row['anchor_id'],strength=args.strength,expected_steps=int(50*args.strength),input=row['O'],input_sha256=row['O_sha256'],V=row['V'],posterior='mode/argmax',pipeline_sha256=hashlib.sha256(inspect.getsource(WanVideoToVideoPipeline).encode()).hexdigest(),seed=int(hashlib.sha256(('G1-20261121|'+row['anchor_id']+'-P').encode()).hexdigest()[:8],16),note='same seed across strengths; compare only matched_V after successful result')
print(json.dumps(contract),flush=True)
if not args.execute:raise SystemExit(0)
O.mkdir(exist_ok=True);dest=O/row['anchor_id']/str(args.strength);dest.mkdir(parents=True,exist_ok=True);assert not (dest/'result.json').exists()
lock=open(R/'runs/prelim_gpu.lock','w');fcntl.flock(lock,fcntl.LOCK_EX)
assert sha(row['O'])==row['O_sha256']
with av.open(row['O']) as c:pixels=np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])
vae=AutoencoderKLWan.from_pretrained(M,subfolder='vae',torch_dtype=torch.bfloat16,local_files_only=True).eval();vae.enable_tiling();vae.enable_slicing()
tr=WanTransformer3DModel.from_pretrained(M,subfolder='transformer',torch_dtype=torch.bfloat16,local_files_only=True).eval()
scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(M,subfolder='scheduler',local_files_only=True);scheduler=FlowMatchEulerDiscreteScheduler.from_config(scheduler.config,shift=3.)
pipe=NativeP(tokenizer=None,text_encoder=None,vae=vae,transformer=tr,scheduler=scheduler);pipe.enable_model_cpu_offload();embeds=torch.load(M/'empty_prompt_embeds.pt',weights_only=True).to('cuda');steps=[]
def cb(p,i,t,kw):
 assert torch.isfinite(kw['latents']).all();steps.append(float(t));print('STEP',i,float(t),flush=True);return kw
torch.cuda.reset_peak_memory_stats();t=time.monotonic()
with torch.inference_mode():frames=pipe(video=[Image.fromarray(x) for x in pixels],height=pixels.shape[1],width=pixels.shape[2],num_inference_steps=50,strength=args.strength,guidance_scale=1.,prompt_embeds=embeds,generator=torch.Generator('cuda').manual_seed(contract['seed']),callback_on_step_end=cb,output_type='np').frames[0]
assert len(steps)==int(50*args.strength) and np.isfinite(frames).all() and len(frames)==49
np.save(dest/'P_float_frames.npy',frames)
# Re-encode exactly the recorded P input under the same mode policy for P2 matched V.
with torch.inference_mode():
 vae.to('cuda');vx=pipe.matched_input_cpu.to('cuda');vz_native=pipe.mode_latent_cpu.to('cuda')
 assert torch.equal(vz_native.cpu(),pipe.mode_latent_cpu), 'exact tensor transfer mismatch'
 vz=vz_native.to(torch.float32)
 lm=torch.tensor(vae.config.latents_mean,device='cuda',dtype=torch.float32).view(1,16,1,1,1);ls=1/torch.tensor(vae.config.latents_std,device='cuda',dtype=torch.float32).view(1,16,1,1,1)
 normalized=(vz-lm)*ls
 # Match pipeline final decode cast and bf16 inverse affine exactly.
 nz=normalized.to(vae.dtype);lm=lm.to(vae.dtype);ls=ls.to(vae.dtype);decoded_latent=nz/ls+lm
 vd=vae.decode(decoded_latent).sample
 assert torch.isfinite(vz).all() and torch.isfinite(vd).all()
 vframes=pipe.video_processor.postprocess_video(vd,output_type='np')[0]
contract['P2_matched_V_policy']='official fp32 normalization then bf16; mode; fp32 mean/std normalization; bf16 inverse affine; same postprocess and quantization; no noise/no transformer'
contract['P_V_mode_latent_elementwise_equal']=True
contract['P_V_latent_policy']='reuse exact recorded P posterior mode tensor; no re-encode'
contract['P_V_input_tensor_sha256']=hashlib.sha256(pipe.matched_input_cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
contract['V_tensor_dtypes']={'input':str(vx.dtype),'posterior_mode':str(vz.dtype),'normalized':str(normalized.dtype),'decode_latent':str(decoded_latent.dtype),'decoded':str(vd.dtype)}
contract.update(seconds=time.monotonic()-t,peak_allocated=torch.cuda.max_memory_allocated(),timesteps=steps,finite=True)
# Lossless FFV1 RGB, native rational fps from shared P1 receipt.
import subprocess
def quantize(x):return (x.clip(0,1)*255).round().astype('uint8')
pix=quantize(frames);path=dest/'P.mkv'
subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',str(pixels.shape[2])+'x'+str(pixels.shape[1]),'-r',row['fps'],'-i','pipe:0','-an','-c:v','ffv1','-level','3','-pix_fmt','bgr0',str(path)],input=pix.tobytes(),check=True)
vp=dest/'V_matched.mkv'
subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',str(pixels.shape[2])+'x'+str(pixels.shape[1]),'-r',row['fps'],'-i','pipe:0','-an','-c:v','ffv1','-level','3','-pix_fmt','bgr0',str(vp)],input=quantize(vframes).tobytes(),check=True)
with av.open(path) as c:assert np.array_equal(np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)]),pix)
with av.open(vp) as c:assert np.array_equal(np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)]),quantize(vframes))
contract['FFV1_RGB_roundtrip_equal']=True
contract.update(status='complete',comparison_V=str(vp),matched_V=str(vp),matched_V_sha256=sha(vp),output=str(path),output_sha256=sha(path));(dest/'result.json').write_text(json.dumps(contract,indent=2))
