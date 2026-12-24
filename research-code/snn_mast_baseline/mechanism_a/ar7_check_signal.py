"""Independent checks of the A-R7 signal seal and reconstructed readout from IDs. CPU only."""
import numpy as np
import torch
from ar5_recheck import check
from ar7_core import RUN, sha


def compare(checks,row,expected,ints=False):
    cast = int if ints else float
    checks.match(list(expected.values()),[cast(row[k]) for k in expected],','.join(expected),ints)


def audit_guard(checks,row,x,y,act,diff):
    n,t = y.shape[:2]
    clips = np.count_nonzero(act[...,1].sum(1))
    elements = n*t*27440
    hits = int(act[...,1].sum())
    ints = dict(n=n,targets=t,changed_clips=clips,elements=elements,changed_elements=hits)
    nums = dict(changed_fraction=clips/n,element_fraction=hits/elements,
                history_mad=diff[:,:,0].mean(),voltage_mad=diff[:,:,1].mean(),activation_mad=diff[:,:,2].mean())
    stable = True
    for k,f in [('low',lambda a:a<.01),('high',lambda a:a>.99)]:
        left,right = [np.count_nonzero(f(g[:,:,0]),axis=0) for g in (x,y)]
        delta = right-left
        nums.update({k+'_t0':left.sum()/(n*t),k:right.sum()/(n*t),k+'_pp':delta.sum()*100/(n*t),
                     k+'_worst_step_pp':max(abs(delta))*100/n})
        stable &= abs(delta.sum())*20 <= n*t
    for i,k in enumerate(('mean','max','sd')):
        rms,steps=[],[]
        for gate,suffix in [(x,'0'),(y,'')]:
            mat=gate[:,:,i]
            v = np.sum((mat-np.mean(mat,axis=0))**2,axis=0)/len(mat)
            width = (sum(v)/t)**.5
            ints[k+'_floor'+suffix]=int(width<1e-6)
            ints[k+'_step_floors'+suffix]=int((np.sqrt(v)<1e-6).sum())
            nums[k+'_s'+suffix]=width
            rms.append(max(width,1e-6))
            steps.append(np.maximum(np.sqrt(v),1e-6))
        ratio=rms[1]/rms[0]
        nums.update({k+'_ratio':ratio,k+'_min_step_ratio':min(steps[1]/steps[0]),
                     k+'_max_step_ratio':max(steps[1]/steps[0])})
        stable &= .75<=ratio<=4/3
    good = 10*clips>=n
    ints.update(dose_ok=int(good),range_ok=int(stable))
    compare(checks,row,ints,True)
    compare(checks,row,nums)
    return int(good),int(stable)


def head_replay(state,data,tag,model,checks):
    """Apply O directly to gate statistics and project one temporal impulse at a time."""
    z = {k:v.double().numpy() for k,v in state.items() if k.startswith(('auxiliary_head','anomaly_','gate_projection'))}
    gate = data['gates'].astype(float)
    w = z['auxiliary_head.weight'].ravel()
    mix = torch.softmax(state['anomaly_weights'].double(),dim=0).numpy()
    def evaluate(x):
        signal=x@mix
        trace = np.empty_like(signal)
        last=0.
        for t in range(8):
            trace[...,t]=last=(last+signal[...,t])/2
        ema = trace@z['anomaly_projection.weight'].T
        pos = x.reshape(*x.shape[:2],24)@z['gate_projection.weight'].T
        return np.stack((ema@w[:128],pos@w[128:]),axis=-1)
    off = np.array([z['anomaly_projection.bias']@w[:128],z['gate_projection.bias']@w[128:]])
    bias = float(z['auxiliary_head.bias'][0])
    total = evaluate(gate)+off
    err=float(np.abs(total.sum(2)+bias-data['logits']).max())
    check(err <= 1e-5 and np.abs(total-data['paths']).max()<=1e-5,'original readout')
    checks.match(err,model['errors']['logit'],'reconstruction maximum')
    f = RUN/'readout'/(tag+'.npz')
    sha(f,model['sha256'])
    with np.load(f,allow_pickle=False) as archive:
        checks.match(archive['rows'],data['rows'],'head rows',True)
        checks.match(archive['offset'],off,'offset')
        checks.match(archive['bias'],bias,'final bias')
        steps = archive['per_step']
    # Linear basis probing gives the per-step coefficients without using a triangular matrix.
    coef = evaluate(np.eye(24).reshape(24,1,8,3)).reshape(8,3,2)
    own = gate[:,:,:,0,None]*coef[:,0]+gate[:,:,:,1,None]*coef[:,1]+gate[:,:,:,2,None]*coef[:,2]
    checks.match(own,steps,'two paths per row and step')
    checks.match(own.sum(2)+off,total,'sum across time')
    return own,off.sum()+bias,err


def audit_groups(cell,data,panel_rows,cal,parts,offset,tables,checks,guards):
    s,d,arm = cell
    lookup = {int(i):j for j,i in enumerate(data['rows'])}
    sections = {'cal':cal}
    for n,ids in panel_rows.items():
        for k,r in zip(('real','seen','held'),([0,1,2] if d=='H' else [0,2,1]),strict=True):
            sections[f'{n}-{k}']=ids[r]
    layers = ('history','v','activation','fusion',*(f'block{i}' for i in range(1,9)),'gate_map','gate_stats')
    for name,ids in sections.items():
        ix=np.array([lookup[i] for i in ids])
        gates = data['gates'][ix].astype(float)
        acts = data['dose'][ix].astype(float)
        n = len(ix)
        for col,method in enumerate(('T0','N','Nlate','F')):
            key = (str(s),d,arm,name,method)
            gate,act=gates[:,col],acts[:,col]
            delta = data['mad'][ix,col-1].astype(float) if col else np.zeros((n,8,14))
            l = [8,3,5,5][col]
            check(not delta[:,:l].any() and not act[:,:l,1].any() and
                  np.array_equal(gate[:,:l],gates[:,0,:l]),'unaffected steps')
            if col:
                group = audit_guard(checks,tables['guards'].pop(key),gates[:,0,l:],gate[:,l:],act[:,l:],delta[:,l:])
                if name in ('cal','989-real','989-held'):
                    guards[arm][method].append(group)
                active = np.zeros((n,8-l),bool)
                for j,k in enumerate(layers):
                    value = delta[:,l:,j]
                    now=value!=0
                    row = tables['layers'].pop((*key,k))
                    compare(checks,row,dict(clip_steps=value.size,changed=now.sum(),appeared=(now&~active).sum(),
                                             vanished=(active&~now).sum()),True)
                    compare(checks,row,dict(mad=value.mean()))
                    active=now
            score = data['logits'][ix,col].astype(float)
            diff = score-data['logits'][ix,0]
            projection = data['projection_mad'][ix,col-1].astype(float) if col else np.zeros(n)
            seen = np.any(delta[:,:,-1]!=0,axis=1)
            flips = data['decisions'][ix,col]!=data['decisions'][ix,0]
            row = tables['scores'].pop(key)
            compare(checks,row,dict(n=n,changed_stats=seen.sum(),changed_projection=np.count_nonzero(projection),
                    lost_at_projection=(seen & (projection==0)).sum(),changed_logit=np.count_nonzero(diff),
                    lost_at_logit=((projection>0)&(diff==0)).sum(),changed5=flips[:,0].sum(),changed1=flips[:,1].sum()),True)
            branch = parts[ix,col].mean(0)
            compare(checks,row,dict(mean=score.mean(),sd=score.std(),delta=diff.mean(),abs_delta=np.abs(diff).mean(),
                projection_mad=projection.mean(),ema=branch[:,0].sum(),position=branch[:,1].sum(),intercept=offset))
            for t in range(8):
                level = tables['steps'].pop((*key,str(t)))
                item = tables['readout'].pop((*key,str(t)))
                compare(checks,item,dict(ema=branch[t,0],position=branch[t,1]))
                compare(checks,item,dict(n=n),True)
                compare(checks,level,dict(n=n,target=int(t>=l),active_elements=act[:,t,2].sum(),
                        increased=act[:,t,3].sum(),decreased=act[:,t,4].sum(),changed_clips=(act[:,t,1]>0).sum(),
                        elements=n*27440,low=(gate[:,t,0]<.01).sum(),high=(gate[:,t,0]>.99).sum()),True)
                vals=dict(activation=act[:,t,0].mean(),history_mad=delta[:,t,0].mean(),
                          v_mad=delta[:,t,1].mean(),activation_mad=delta[:,t,2].mean())
                for i,k in enumerate(('mean','max','sd')):
                    vals[k]=gate[:,t,i].mean()
                    vals[k+'_between_sd']=gate[:,t,i].std()
                compare(checks,level,vals)
