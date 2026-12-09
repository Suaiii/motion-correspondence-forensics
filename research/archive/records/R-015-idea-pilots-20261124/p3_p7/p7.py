import json,sys,os
from pathlib import Path
import cv2,numpy as np,av
O=Path('/root/autodl-tmp/cvpr27/runs/prelim_p3_p7_20261125')
def mean(x):return float(np.mean(x)) if len(x) else None
def centroid(power,freq):
 d=power.sum();return float((power*freq).sum()/d) if d>1e-12 else None
def calc(path):
 ys=[];ts=[]
 with av.open(path) as c:
  for f in c.decode(video=0):
   if os.environ.get('WINDOW')=='4over3' and ts and float(f.pts*f.time_base)-ts[0]>4/3+1e-9:break
   x=f.to_ndarray(format='rgb24').astype(np.float32)/255;s=min(1,256/max(x.shape[:2]));x=cv2.resize(x,(round(x.shape[1]*s),round(x.shape[0]*s)),interpolation=cv2.INTER_AREA)
   ys.append(x@np.array([.299,.587,.114],np.float32));ts.append(float(f.pts*f.time_base))
 y=np.stack(ys);ts=np.array(ts);dt=np.diff(ts);r=np.diff(y,axis=0);r-=r.mean((1,2),keepdims=True)
 p=abs(np.fft.rfft2(r,axes=(1,2)))**2;p=p.sum(0);p[0,0]=0
 fy=np.fft.fftfreq(y.shape[1])[:,None];fx=np.fft.rfftfreq(y.shape[2])[None,:]
 tp=(abs(np.fft.rfft(r,axis=0))**2).sum((1,2));tp[0]=0;tf=np.fft.rfftfreq(len(r));tc=centroid(tp,tf)
 v=np.diff(y,axis=0)/dt[:,None,None];acc=np.diff(v,axis=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
 h,w=y.shape[1:];xx,yy=np.meshgrid(np.arange(8,w-8,16),np.arange(8,h-8,16));pos=np.stack([xx.ravel(),yy.ravel()],1).astype(np.float32);valid=np.ones(len(pos),bool);prev=None;curvs=[];ai=[];asec=[];counts=[]
 for t in range(len(y)-1):
  a=(y[t]*255).astype('uint8');b=(y[t+1]*255).astype('uint8');args=(None,.5,3,15,3,5,1.2,0)
  flow=cv2.calcOpticalFlowFarneback(a,b,*args);back=cv2.calcOpticalFlowFarneback(b,a,*args)
  def sample(z,p):return cv2.remap(z,p[:,0].reshape(-1,1),p[:,1].reshape(-1,1),cv2.INTER_LINEAR).reshape(-1,2)
  step=sample(flow,pos);new=pos+step;fb=sample(back,new)
  valid &= (new[:,0]>=0)&(new[:,0]<w-1)&(new[:,1]>=0)&(new[:,1]<h-1)&(np.linalg.norm(step+fb,axis=1)<=1)
  if prev is not None:
   den=(.5*(np.linalg.norm(prev,axis=1)+np.linalg.norm(step,axis=1)))**2;good=valid&(den>1e-6)
   curvs.extend((np.linalg.norm(step[good]-prev[good],axis=1)/den[good]).tolist());ai.extend(np.linalg.norm(step[valid]-prev[valid],axis=1).tolist());asec.extend((np.linalg.norm(step[valid]/dt[t]-prev[valid]/dt[t-1],axis=1)/((dt[t]+dt[t-1])/2)).tolist())
  counts.append(int(valid.sum()));prev=step;pos=new
 regular=dt.std()/dt.mean()<=1e-3
 return dict(frames=len(y),spatial_residual_centroid=centroid(p,np.sqrt(fx*fx+fy*fy)),temporal_residual_centroid_per_frame=tc,temporal_residual_centroid_hz=tc/dt.mean() if regular and tc is not None else None,second_difference_rms=float(np.sqrt(np.mean(np.diff(y,n=2,axis=0)**2))),second_difference_rms_per_second2=float(np.sqrt(np.mean(acc**2))),curvature=mean(curvs),trajectory_accel_per_frame2=mean(ai),trajectory_accel_per_second2=mean(asec),valid_trajectory_counts=counts,regular_pts=bool(regular),cv2=cv2.__version__)
if __name__=='__main__':
 done=set();out=O/('p7_window4over3.jsonl' if os.environ.get('WINDOW')=='4over3' else 'p7.jsonl')
 if out.exists():done={x['path'] for x in map(json.loads,out.open())}
 with out.open('a') as f:
  for receipt in sorted((O/'media').rglob('receipt.json')):
   r=json.loads(receipt.read_text())
   if r['path'] in done:continue
   try:r['p7']=calc(r['path'])
   except Exception as e:r['error']=repr(e)
   f.write(json.dumps(r)+'\n');f.flush();print(r['generator'],r['condition'],r.get('error','ok'),flush=True)
