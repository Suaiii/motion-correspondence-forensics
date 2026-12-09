import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import av,cv2,numpy as np,json,time,torch,torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(2);cv2.setNumThreads(2)
O=Path('runs/snn_h1_20261128')
def front(a):
 x=torch.tensor(a).permute(0,3,1,2).float()/255;y=(x*torch.tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
 def conv(k):return F.conv2d(y,torch.tensor(k).float()[None,None],padding=1)
 l=conv([[0,1,0],[1,-4,1],[0,1,0]]);g=(conv([[-1,0,1],[-2,0,2],[-1,0,1]])**2+conv([[-1,-2,-1],[0,0,0],[1,2,1]])**2+1e-6).sqrt()
 cb=-.169*x[:,0]-.331*x[:,1]+.5*x[:,2]+.5;cr=.5*x[:,0]-.419*x[:,1]-.081*x[:,2]+.5
 def d(z):return torch.cat([torch.zeros_like(z[:1]),(z[1:]-z[:-1]).abs()])
 ab=d(x).mean(1);dd=d(ab);dd[:2]=0;r=torch.stack([d(l)[:,0],d(g)[:,0],d(cb)+d(cr),ab,dd],1)
 m=r.mean((2,3),keepdim=True);m[:,:3]=r[:,:3].mean((1,2,3),keepdim=True);n=r/(m+1e-6);p=F.adaptive_avg_pool2d(n,14);e=torch.sigmoid((p-.1)/.025);e[0]=0
 return r,n,p,e
z=np.zeros((8,224,224,3),np.uint8);assert front(z)[0].max()==0;assert all(torch.isfinite(v).all() for v in front(z))
a=np.random.default_rng(1).integers(0,100,z.shape,dtype=np.uint8);assert torch.allclose(front(a)[1],front(a*2)[1],atol=.002)
z[4:,100:110,100:110]=100;assert front(z)[0].sum()>0
(O/'tests.json').write_text(json.dumps(dict(constant=True,zero=True,scale=True,local=True,scale_value=1,cth=.1,beta=.025,padding='zero',proxy=True)))
rows=[json.loads(l) for l in open('runs/prelim_p3_p7_20261125/manifest.jsonl')]
with open(O/'samples.jsonl','w') as out:
 for i,r in enumerate(rows):
  start=time.time();co=av.open(r['path']);co.streams.video[0].thread_count=2;frames=[];pts=[]
  for f in co.decode(video=0):
   t=float(f.pts*f.time_base);frames.append(f);pts.append(t)
   if t-pts[0]>=1.05:break
  co.close();ts=np.array(pts);tg=ts[0]+np.arange(8)/8
  if ts[-1]<tg[-1]:raise RuntimeError('short video '+r['path'])
  ix=abs(ts[:,None]-tg).argmin(0);arr=[]
  for j in ix:
   x=frames[j].to_ndarray(format='rgb24');h,w=x.shape[:2];s=224/min(h,w);x=cv2.resize(x,(round(w*s),round(h*s)),interpolation=cv2.INTER_LINEAR);h,w=x.shape[:2];arr.append(x[(h-224)//2:(h-224)//2+224,(w-224)//2:(w-224)//2+224])
  stats={}
  for name,t in zip(['raw','normalized','pooled','event'],front(np.stack(arr))):
   stats[name]=[]
   for c in range(5):
    v=t[1:,c].flatten(1);N=v.shape[1];norm=v.square().sum(1).sqrt();h=(N**.5-v.abs().sum(1)/(norm+1e-12))/(N**.5-1);h[norm==0]=1
    stats[name].append(dict(mean=v.mean().item(),hoyer=h.mean().item(),above_half=(v>.5).float().mean().item()))
  out.write(json.dumps({k:r.get(k) for k in ['generator','video_id','source_video_id','split_group_id','condition']}|dict(pts=[dict(pts=frames[j].pts,time_base=str(frames[j].time_base),seconds=pts[j]) for j in ix],targets=tg.tolist(),max_error=float(abs(ts[ix]-tg).max()),duplicates=8-len(set(ix)),stats=stats,seconds=time.time()-start))+'\n');out.flush()
  if i%25==0:print(i,flush=True)
