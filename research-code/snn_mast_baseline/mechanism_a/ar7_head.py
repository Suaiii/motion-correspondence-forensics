"""CPU readout audit after signal seal. Expand EMA and direct-position coefficients in FP64."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from time import perf_counter
import numpy as np
import torch
from ar7_core import (B4, CELLS, CFG, CONDITIONS, EXPORT, REFERENCE, RUN, check, check_run,
                      chunks, groups, label, read, report, save, sha, table, view_index)


def weights(state):
    p = {k:v.double().numpy() for k,v in state.items() if k.startswith(('auxiliary_head.','anomaly_','gate_projection.'))}
    ema,pos = p['auxiliary_head.weight'][0].reshape(2,-1)
    t = np.arange(8)
    kernel = np.tril(.5**(1+t[:,None]-t[None,:]))
    mix = np.exp(p['anomaly_weights'])
    w = np.stack((np.outer(ema@p['anomaly_projection.weight']@kernel,mix/mix.sum()),
                  (pos@p['gate_projection.weight']).reshape(8,3)))
    offset = np.array([ema@p['anomaly_projection.bias'],pos@p['gate_projection.bias']])
    return w,offset,float(p['auxiliary_head.bias'][0])


def decompose(data, state):
    w,offset,bias = weights(state)
    per_step = np.einsum('bctk,ptk->bctp',data['gates'].astype(float),w)
    branches = per_step.sum(2)+offset
    recon = branches.sum(-1)+bias
    errs = dict(logit=float(np.abs(data['logits']-recon).max()),
                paths=float(np.abs(data['paths']-branches).max()),
                linear=float(np.abs(data['paths'].sum(-1)+bias-data['logits']).max()))
    check(max(errs.values())<=CFG['head_tolerance'],'O head reconstruction')
    return per_step,offset,bias,errs


def main():
    start = perf_counter()
    check_run()
    signal = read(RUN/'signal.json')
    check(signal['status']=='pass' and signal['commit']==RUN.name and
          signal['admission_sha256']==sha(RUN/'admission12.json'), 'signal before scores')
    for key,seal in signal['exports'].items():
        sha(EXPORT/(key+'.csv'),seal['sha256'])
    torch.set_num_threads(1)
    views,splits = view_index()
    scores,contributions,models = [],[],{}
    for cell in CELLS:
        tag=label(cell)
        file=B4/'models'/(tag+'-D')/'latest.pt'
        sha(file,REFERENCE['endpoints'][tag+'-D']['checkpoint_sha256'])
        state = torch.load(file,weights_only=True,map_location='cpu',mmap=True)['model']
        z = chunks(cell,splits,('logits','paths','gates','projection_mad','decisions','mad'))
        pieces,offset,bias,errs = decompose(z,state)
        fp = RUN/'readout'/(tag+'.npz')
        save(fp,rows=z['rows'],per_step=pieces,offset=offset,bias=bias)
        models[tag]=dict(errors=errs,sha256=sha(fp))
        for group,idx in groups(views,splits,cell[1]).items():
            for j,mode in enumerate(CONDITIONS):
                base = dict(seed=cell[0],source=cell[1],arm=cell[2],group=group,method=mode,n=len(idx))
                x = z['logits'][idx,j].astype(float)
                delta = x-z['logits'][idx,0]
                avg = pieces[idx,j].mean(0)
                gate = z['mad'][idx,j-1,:,-1].any(1) if j else np.zeros(len(idx),bool)
                proj = z['projection_mad'][idx,j-1].astype(float) if j else np.zeros(len(idx))
                scores.append(dict(**base,mean=x.mean(),sd=x.std(),delta=delta.mean(),abs_delta=np.abs(delta).mean(),
                    changed_stats=int(gate.sum()),changed_projection=int((proj>0).sum()),projection_mad=proj.mean(),
                    lost_at_projection=int((gate & (proj==0)).sum()),changed_logit=int((delta!=0).sum()),
                    lost_at_logit=int(((proj>0)&(delta==0)).sum()),
                    changed5=int((z['decisions'][idx,j,0]!=z['decisions'][idx,0,0]).sum()),
                    changed1=int((z['decisions'][idx,j,1]!=z['decisions'][idx,0,1]).sum()),
                    ema=avg[:,0].sum(),position=avg[:,1].sum(),intercept=offset.sum()+bias))
                for t,(a,b) in enumerate(avg):
                    contributions.append(dict(**base,t=t,ema=a,position=b))
    exports = {k:table(EXPORT/(k+'.csv'),v) for k,v in [('scores',scores),('readout',contributions)]}
    report(RUN/'head.json',dict(status='pass',commit=RUN.name,models=models,exports=exports,
           signal_sha256=sha(RUN/'signal.json'),seconds=perf_counter()-start))
    print('O reconstructed',max(obj['errors']['logit'] for obj in models.values()))


if __name__=='__main__':
    main()
