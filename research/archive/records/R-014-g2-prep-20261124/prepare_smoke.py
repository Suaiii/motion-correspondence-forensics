"""One-anchor engineering smoke only. No training or final-set access."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import csv, json, hashlib, subprocess, time, inspect, datetime, gc
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import WanPipeline, WanVideoToVideoPipeline, AutoencoderKLWan
from diffusers import FlowMatchEulerDiscreteScheduler, WanTransformer3DModel
import diffusers, transformers

ROOT=Path('/root/autodl-tmp/cvpr27')
MODEL=ROOT/'models/wan21_t2v_1.3b'
PREP=ROOT/'runs/g2_prep_20261124'
OUT=ROOT/'runs/g2_smoke_20261124'
OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(16)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2))

@torch.inference_mode()
def embeddings():
    started=time.monotonic()
    tokenizer=AutoTokenizer.from_pretrained(MODEL/'tokenizer',local_files_only=True)
    encoder=UMT5EncoderModel.from_pretrained(MODEL/'text_encoder',torch_dtype=torch.bfloat16,local_files_only=True).eval()
    inputs=tokenizer([''],padding='max_length',max_length=512,truncation=True,
                     add_special_tokens=True,return_attention_mask=True,return_tensors='pt')
    mask=inputs.attention_mask
    hidden=encoder(inputs.input_ids,mask).last_hidden_state
    length=int(mask[0].gt(0).sum())
    manual=torch.cat([hidden[0,:length],hidden.new_zeros(512-length,hidden.shape[-1])]).unsqueeze(0)
    pipe=WanPipeline(tokenizer=tokenizer,text_encoder=encoder,transformer=None,vae=None,scheduler=None)
    normal,_=pipe.encode_prompt(prompt='',do_classifier_free_guidance=False,
                               max_sequence_length=512,device=torch.device('cpu'))
    assert torch.equal(manual,normal), 'empty prompt embedding mismatch'
    assert torch.isfinite(manual).all()
    dest=MODEL/'empty_prompt_embeds.pt';torch.save(manual.cpu(),dest)
    receipt={'shape':list(manual.shape),'dtype':str(manual.dtype),'sha256':sha(dest),
             'elementwise_equal_to_WanPipeline_encode_prompt':True,'active_tokens':length,
             'device':'cpu','elapsed_seconds':time.monotonic()-started,'max_sequence_length':512,
             'note':'Empty prompt remains conditioning; guidance=1 disables CFG, not the text-conditioning pathway.'}
    (MODEL/'EMPTY_PROMPT_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
    print('EMBEDDINGS',json.dumps(receipt),flush=True)

def input_window():
    anchor=next(x for x in csv.DictReader((PREP/'anchors.csv').open()) if x['anchor_id']=='G1-A001')
    path=ROOT/anchor['media_path'];assert sha(path)==anchor['media_sha256']
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
         '-show_streams','-show_frames','-show_entries','stream=width,height,time_base:frame=pts,pkt_pts,best_effort_timestamp',
         '-of','json',str(path)]))
    stream=probe['streams'][0];tb=Fraction(stream['time_base'])
    integers=[int(f['pts'] if 'pts' in f else f['pkt_pts']) for f in probe['frames']]
    assert all(a<b for a,b in zip(integers,integers[1:]))
    times=[i*tb for i in integers];start=(times[0]+times[-1]-3)/2
    targets=[start+Fraction(k,16) for k in range(49)]
    indices=[min(range(len(times)),key=lambda i:abs(times[i]-t)) for t in targets]
    assert len(set(indices))==49 and targets[0]>=times[0] and targets[-1]<=times[-1]
    w,h=stream['width'],stream['height']
    cw=min(w,int(h*832/480));ch=min(h,int(w*480/832));cw=cw//2*2;ch=ch//2*2
    assert cw>=832 and ch>=480
    selection='+'.join(f'eq(n\\,{i})' for i in indices)
    filt=f'select={selection},crop={cw}:{ch},scale=832:480:flags=bicubic'
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',filt,
          '-vsync','0','-an','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    pixels=np.frombuffer(raw,dtype=np.uint8).reshape(-1,480,832,3).copy()
    assert pixels.shape==(49,480,832,3)
    np.save(OUT/'O_input.npy',pixels)
    save('INPUT_RECEIPT.json',{'anchor_id':'G1-A001','source':str(path),'source_sha256':sha(path),
         'time_base':str(tb),'native_indices':indices,'native_pts':[integers[i] for i in indices],
         'target_times':[str(t) for t in targets],'unique_frames':len(set(indices)),
         'center_crop':[cw,ch],'shape':list(pixels.shape),'raw_npy_sha256':sha(OUT/'O_input.npy'),
         'ffmpeg':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],
         'input_policy':'V/P receive the same raw normalized O frames before output encoding'})
    encode('O',pixels)

def encode(variant,pixels):
    path=OUT/(variant+'.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x480',
        '-r','16','-i','pipe:0','-an','-c:v','libx264','-crf','18','-preset','medium',
        '-pix_fmt','yuv420p',str(path)],input=np.ascontiguousarray(pixels).tobytes(),check=True)
    if variant in ['V','P']:Image.fromarray(pixels[24]).save(OUT/(variant+'_mid.png'))
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
         '-show_entries','stream=width,height,avg_frame_rate,nb_read_frames,codec_name,pix_fmt','-of','json',str(path)]))
    stream=probe['streams'][0];assert int(stream['nb_read_frames'])==49
    assert (stream['width'],stream['height'],stream['avg_frame_rate'])==(832,480,'16/1')
    save(variant+'_FILE_RECEIPT.json',{'sha256':sha(path),'bytes':path.stat().st_size,'probe':stream})

class SmokeWanV2V(WanVideoToVideoPipeline):
    # Upstream 0.39.0 preprocesses RGB in fp32; explicitly match the locked bf16 VAE.
    def prepare_latents(self, video=None, *args, **kwargs):
        if video is not None:video=video.to(dtype=self.vae.dtype)
        return super().prepare_latents(video,*args,**kwargs)

@torch.inference_mode()
def variants():
    assert not (OUT/'SMOKE_RESULT.json').exists(), 'Do not silently rerun completed variants'
    pixels=np.load(OUT/'O_input.npy')
    result={'status':'running','torch':torch.__version__,'diffusers':diffusers.__version__,
            'transformers':transformers.__version__,'shape':[49,480,832],
            'draft_only':True,'training_started':False,
            'memory_strategy':'VAE tiling+slicing; P model CPU offload; no input reduction',
            'pipeline_source_sha256':hashlib.sha256(inspect.getsource(WanVideoToVideoPipeline).encode()).hexdigest()}
    save('SMOKE_RESULT.json',result)
    phase='V'
    try:
        vae=AutoencoderKLWan.from_pretrained(MODEL,subfolder='vae',torch_dtype=torch.bfloat16,local_files_only=True).eval()
        vae.enable_tiling();vae.enable_slicing();vae.to('cuda')
        x=torch.from_numpy(pixels).permute(3,0,1,2).unsqueeze(0).to('cuda',torch.bfloat16)/127.5-1
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
        latent=vae.encode(x).latent_dist.mode();decoded=vae.decode(latent).sample
        assert torch.isfinite(latent).all() and torch.isfinite(decoded).all()
        torch.cuda.synchronize()
        result['V']={'seconds':time.monotonic()-t,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                      'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'latent_shape':list(latent.shape)}
        video=((decoded[0].float().permute(1,2,3,0).clamp(-1,1)+1)/2*255).round().byte().cpu().numpy()
        encode('V',video);print('V_COMPLETE',json.dumps(result['V']),flush=True);save('SMOKE_RESULT.json',result)
        del x,latent,decoded;vae.to('cpu');gc.collect();torch.cuda.empty_cache()
        phase='P'
        transformer=WanTransformer3DModel.from_pretrained(MODEL,subfolder='transformer',torch_dtype=torch.bfloat16,local_files_only=True).eval()
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL,subfolder='scheduler',local_files_only=True)
        scheduler=FlowMatchEulerDiscreteScheduler.from_config(scheduler.config,shift=3.0)
        pipe=SmokeWanV2V(tokenizer=None,text_encoder=None,vae=vae,transformer=transformer,scheduler=scheduler)
        pipe.enable_model_cpu_offload()
        variant_id='G1-A001-P';seed=int(hashlib.sha256(('G1-20261121|'+variant_id).encode()).hexdigest()[:8],16)
        embeds=torch.load(MODEL/'empty_prompt_embeds.pt',weights_only=True)
        steps=[]
        def callback(p,i,t,kwargs):
            assert torch.isfinite(kwargs['latents']).all(), 'Nonfinite P latents'
            steps.append(float(t));print('P_STEP',i+1,float(t),flush=True)
            return kwargs
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic()
        frames=pipe(video=[Image.fromarray(v) for v in pixels],prompt_embeds=embeds,
             height=480,width=832,num_inference_steps=50,strength=0.5,guidance_scale=1.0,
             generator=torch.Generator('cuda').manual_seed(seed),output_type='np',
             callback_on_step_end=callback).frames[0]
        torch.cuda.synchronize()
        assert len(steps)==25 and np.isfinite(frames).all()
        result['P']={'seconds':time.monotonic()-t,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                     'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'variant_id':variant_id,'seed':seed,
                     'steps_executed':len(steps),'timesteps':steps,'scheduler':dict(scheduler.config),
                     'text_conditioning':'empty embedding; CFG disabled, text conditioning retained'}
        encode('P',(frames.clip(0,1)*255).round().astype(np.uint8))
        result['status']='complete';print('P_COMPLETE',json.dumps(result['P']),flush=True)
    except Exception as e:
        result['status']='failed';result['failed_phase']=phase;result['error_type']=type(e).__name__;result['error']=str(e)
        result['failure_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        raise
    finally:save('SMOKE_RESULT.json',result)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['input','embeddings','variants']);args=p.parse_args()
    {'input':input_window,'embeddings':embeddings,'variants':variants}[args.stage]()
