"""Training-only channel selection. Only the input to fusion can be rewritten."""
import numpy as np
import torch
from contract import CFG,FIELDS,check


def select(activity):
    check(activity.shape==(798,7,20) and np.isfinite(activity).all() and
          activity.min()>=0 and activity.max()<=1,'training means')
    real,fake = np.split(activity,2)
    mu,sd = activity.mean(0),activity.std(0,ddof=1)
    pooled = np.sqrt((real.var(0,ddof=1)+fake.var(0,ddof=1))/2)
    good = (pooled>0) & ((np.ptp(real,axis=0)>0)|(np.ptp(fake,axis=0)>0))
    check((good.sum(1)>=2).all(),'no eligible matched pair')
    effect = np.divide(fake.mean(0)-real.mean(0),pooled,out=np.zeros_like(pooled),where=good)
    g = np.arange(7)
    p = np.where(good,abs(effect),-np.inf).argmax(1)
    dist = np.hypot(mu-mu[g,p,None],sd-sd[g,p,None])
    eligible = good.copy()
    eligible[g,p] = False
    c = np.where(eligible,dist,np.inf).argmin(1)
    a,b = CFG['matching']['ratio_bounds']
    rows = []
    for i,j,k in zip(g,p,c,strict=True):
        smd = abs(mu[i,j]-mu[i,k])/np.hypot(sd[i,j],sd[i,k])*np.sqrt(2)
        ratio = sd[i,j]/sd[i,k]
        rows.append(dict(group=i,p=j,c=k,p_flat=i*20+j,c_flat=i*20+k,eligible=good[i].sum(),
            p_real=real[:,i,j].mean(),p_fake=fake[:,i,j].mean(),c_real=real[:,i,k].mean(),c_fake=fake[:,i,k].mean(),
            p_d=effect[i,j],c_d=effect[i,k],p_mean=mu[i,j],c_mean=mu[i,k],p_sd=sd[i,j],c_sd=sd[i,k],
            distance=dist[i,k],abs_smd=smd,sd_ratio=ratio,
            activity_flag=int(smd>CFG['matching']['max_abs_smd'] or not a<=ratio<=b)))
    return np.stack([20*g+p,20*g+c]),rows


def view(x):
    check(x.ndim==4 and x.shape[1:]==(140,14,14) and x.shape[0]%8==0,'fusion layout')
    return x.unflatten(0,(-1,8))


def means(x):
    return view(x)[:,1:].double().mean((1,3,4)).reshape(-1,7,20)


def exchange(x,ids,donor):
    """Replace a B×7×k×14×14 subset. Never give a writeable reference to the recurrence."""
    a = view(x)
    check(ids.ndim==1 and ids.numel() in (0,7) and donor.shape==(len(a),7,len(ids),14,14)
          and donor.dtype==x.dtype,'donor layout')
    y = a.clone()
    y[:,1:].index_copy_(2,ids,donor)
    return y.flatten(0,1)


def dose(u,original):
    check(u.shape==original.shape and u.shape[1:]==(7,7,14,14),'selected positions')
    delta = original.double()-u.double()
    columns = (delta.abs(),delta!=0,u==0,original==0,u==1,original==1,u,original,delta,delta>0,delta<0)
    check(len(columns)==len(FIELDS),'diagnostics layout')
    return torch.stack([x.sum((1,3,4),dtype=torch.float64) for x in columns],-1)


def replay_check(got,ref,cuts,own):
    check(got.shape==ref.shape and np.isfinite(got).all(),'replay shape')
    gap = float(abs(got-ref).max())
    counts = [[int(np.count_nonzero((got>c)!=(ref>t))) for c,t in zip(test,cuts,strict=True)] for test in (cuts,own)]
    check(gap<=CFG['max_logit_difference'] and counts==[[0,0],[0,0]],f'stop, original replay {gap}, {counts}')
    return dict(count=len(got),max_abs=gap,fixed_flips=counts[0],reranked_flips=counts[1])
