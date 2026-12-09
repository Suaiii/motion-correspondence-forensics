import os,json,subprocess,tempfile,time,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
out=Path('runs/snn_h3_20261128')
rows=[json.loads(l) for l in open('runs/prelim_p3_p7_20261125/manifest.jsonl')]
def run(a): return subprocess.check_output(a,stderr=subprocess.PIPE)
def decode(p):
 return np.frombuffer(run(['ffmpeg','-v','error','-threads','2','-i',str(p),'-t','1','-vf','fps=8,scale=224:224:flags=bilinear','-threads','2','-f','rawvideo','-pix_fmt','gray','-']),np.uint8).astype(np.float32)
protocol={'prediction':'Within-source CRF rank correlation >=0.8; classes similar; scaling worse. Recovery is not disentanglement.','window':'first 1 second; retain native size and fps for encoding; measurement 8fps 224x224 gray bilinear','encoder':'libx264 medium yuv420p threads2; CRF grid 18,28,38; no audio; temp lifecycle','response':'gray MSE versus original decoded video window, average of 3 log1p MSE responses; higher response predicted lower prior CRF','ffmpeg':run(['ffmpeg','-version']).decode().splitlines()[0],'scope':'1800 exposed development inputs; no training'}
(out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
limit=int(sys.argv[1]) if len(sys.argv)>1 else len(rows)
done=set()
if (out/'responses.jsonl').exists():
 for l in open(out/'responses.jsonl'):
  z=json.loads(l);done.add((z['generator'],z['video_id'],z['condition']))
for i,r in enumerate(rows[:limit]):
 key=(r['generator'],r['video_id'],r['condition'])
 if key in done: continue
 t=time.time(); z={k:r.get(k) for k in ['generator','video_id','source_video_id','split_group_id','condition','sha256']}
 try:
  a=decode(r['path']);values=[]
  with tempfile.TemporaryDirectory(prefix='h3_') as td:
   for q in [18,28,38]:
    p=Path(td)/'p.mp4'
    run(['ffmpeg','-v','error','-y','-threads','2','-i',r['path'],'-t','1','-an','-c:v','libx264','-preset','medium','-crf',str(q),'-pix_fmt','yuv420p','-threads','2',str(p)])
    b=decode(p); n=min(len(a),len(b));values.append(float(np.mean((a[:n]-b[:n])**2)))
  z.update(mse=values,response=float(np.mean(np.log1p(values))),samples=len(a))
 except Exception as e:z['error']=str(e)
 z['seconds']=time.time()-t
 with open(out/'responses.jsonl','a') as f:f.write(json.dumps(z)+'\n')
 print(i,key,z.get('mse'),z['seconds'],flush=True)
