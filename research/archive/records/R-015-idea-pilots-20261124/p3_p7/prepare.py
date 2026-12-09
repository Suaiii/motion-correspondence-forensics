import os,json,hashlib,subprocess,sys
from pathlib import Path
R=Path('/root/autodl-tmp/cvpr27');O=R/'runs/prelim_p3_p7_20261125';D=R/'data/dev_test/aigvdbench'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(c):
 p=subprocess.run(c,capture_output=True,text=True)
 if p.returncode:raise RuntimeError(p.stderr[-4000:])
 return p.stdout
receipt=json.load(open(D/'RECEIPT.json'))['files'];selected=[]
# Frozen receipt order is official test order; one clip per source per arm.
for g in ['real','HunyuanVideo','Wan2.1_same_vae']:
 seen=set()
 for x in receipt:
  if x['generator']!=g or x['source_video_id'] in seen:continue
  seen.add(x['source_video_id']);selected.append(x)
  if len(seen)==24:break
 assert len(seen)==24,(g,len(seen))
(O/'selection24.json').write_text(json.dumps(selected,indent=2))
sys.path.insert(0,str(O/'vendor/vae-rhythm-main'))
from vae_rhythm.cadet.frames import clip_frames,FRAME_IDX
import numpy as np
conditions=[('original',[])]
for crf in [23,28,33,38]:
 for bf in ['default','bf0']:
  conditions.append((f'x264_crf{crf}_{bf}',['-c:v','libx264','-crf',str(crf),'-preset','medium']+(['-bf','0'] if bf=='bf0' else [])))
conditions += [('x265_crf28_default',['-c:v','libx265','-crf','28','-preset','medium','-x265-params','pools=2:frame-threads=1'])]
# Single-factor scale/fps controls; both sides receive identical absolute targets.
for f in [24,30]:conditions.append((f'fps{f}_dupdrop',['-vf',f'fps={f}','-c:v','libx264','-crf','23','-preset','medium']))
for s in [.5,.75,1.25]:conditions.append((f'scale{s}',['-vf',f'scale=trunc(iw*{s}/2)*2:trunc(ih*{s}/2)*2:flags=bicubic','-c:v','libx264','-crf','23','-preset','medium']))
(O/'CONDITIONS.json').write_text(json.dumps(conditions,indent=2))
if os.environ.get('SANITY')=='1':
 selected=[selected[0],selected[24],selected[48]]
 conditions=[c for c in conditions if c[0] in ['original','x264_crf28_default']]
with (O/'manifest.jsonl').open('a') as mf:
 for name,opts in conditions:
  for ix,x in enumerate(selected):
   source=D/x['local_path'];assert sha(source)==x['sha256']
   dest=O/'media'/x['generator']/Path(x['video_id']).stem/name;dest.mkdir(parents=True,exist_ok=True)
   outfile=source if name=='original' else dest/'video.mp4'
   ready=dest/'receipt.json'
   if ready.exists():continue
   command=None
   if name!='original':
    command=['ffmpeg','-v','error','-y','-threads','2','-i',str(source),'-map','0:v:0','-an']+opts+['-threads','2','-pix_fmt','yuv420p',str(outfile)]
    run(command)
   probe=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_frames','-show_entries','stream=width,height,time_base,avg_frame_rate:frame=pts,pkt_pts,best_effort_timestamp,pict_type','-of','json',str(outfile)]))
   (dest/'pts_types.json').write_text(json.dumps(probe))
   frames=clip_frames(str(outfile))[FRAME_IDX];np.save(dest/'cadet_frames.npy',frames)
   row=dict(x,condition=name,path=str(outfile),sha256=sha(outfile),input_sha256=x['sha256'],command=command,frames_sha256=sha(dest/'cadet_frames.npy'),cache=str(dest/'cadet_frames.npy'),frame_indices=list(range(0,29,4)),frame_count=len(probe['frames']),stream=probe['streams'][0])
   ready.write_text(json.dumps(row,indent=2));mf.write(json.dumps(row)+'\n');mf.flush()
   print('DONE',name,ix+1,x['generator'],x['video_id'],flush=True)
