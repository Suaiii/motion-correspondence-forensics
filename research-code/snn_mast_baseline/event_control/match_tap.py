"""Linear population decoding after the frozen detector's first spiking layer."""
import time
import numpy as np
import torch
import match_bank as b
from match_bank import main, checks, pin, read, sha, check, free, DATA, lock_new, swap
from cache import Cache
from engine import configure, model_hash

CFG = read(main.DOC/'tap.json')
OUT = main.OUT/CFG['run']


def first(net,x):
    g = net.grid(x)
    z = net.channel_norm(net.channel_conv(g.flatten(0,1)))
    p = z.view(len(x),8,7,20,14,14)
    return net.input_dynamics(p)


def fit_decoder(net,clean):
    xx,xy,n = 0.,0.,0
    for ix in clean.train.split(CFG['batch']):
        x = clean.x[ix]
        v = first(net,x)[:,2:,:,:,::2,::2].double().permute(2,0,1,4,5,3).reshape(7,-1,20)
        design = torch.cat((v,torch.ones_like(v[:,:,:1])),2)
        raw = x[:,2:,:,::2,::2].double().transpose(0,2).transpose(1,2).reshape(7,-1,1)
        xx += design.transpose(1,2)@design
        xy += design.transpose(1,2)@(raw/(1+raw))
        n += design.shape[1]
    check(n==12000*6*49,'train samples')
    penalty = CFG['ridge']*torch.eye(21,dtype=torch.double)
    penalty[-1,-1] = 0
    return torch.linalg.solve(xx/n+penalty,xy/n).squeeze(2)


def transform(net,cache,w,ids,held):
    check(ids==[r['sample_id'] for r in cache.rows],'cache alignment')
    blocks = []
    moments = 0.
    count = 0
    for k,x in enumerate(cache.x.split(CFG['batch'])):
        y = first(net,x)
        z = (torch.einsum('btckhw,ck->btchw',y.double(),w[:,:20]) + w[None,None,:,20,None,None])
        z[:,0] = 0
        z[:,1,[4,6]] = 0
        valid = torch.tensor([i in held for i in ids[k*CFG['batch']:k*CFG['batch']+len(x)]])
        if valid.any():
            v = x[valid,2:].double()
            v = v/(1+v)
            err = z[valid,2:]-v
            moments += torch.stack([f.sum((0,1,3,4)) for f in (v,v.square(),err.square())])
            count += int(valid.sum())*6*196
        scale = (z.var((-1,-2),unbiased=False,keepdim=True)+.02**2).sqrt()
        blocks.append(torch.cat((b.extract(z)[1],b.extract(z/scale)[1][:,112:]),1).numpy())
    check(count==len(held)*6*196,'reconstruction coverage')
    m,m2,mse = moments/count
    return np.vstack(blocks),dict(positions=count,rmse=mse.sqrt().tolist(),r2=(1-mse/(m2-m.square())).tolist())


@torch.inference_mode()
def load(seed,arm,clean,crf,ids):
    net,_,meta = swap.load(seed,arm,clean,crf,ids,torch.device('cpu'))
    x = clean.x[clean.train[:2]]
    check(torch.equal(net(x,True)[1]['levels'],first(net,x)),'not the input layer')
    w = fit_decoder(net,clean)
    return net,meta,w


def run():
    v = main.version()
    start = time.monotonic()
    configure()
    torch.set_num_threads(5)
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean = Cache('clean')
    crf = Cache('crf32',clean=clean)
    cal = checks.align(ids,sets['calibration'])
    panels = b.panels(rows,sets,ids,cids,edges)
    predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,weights,decoded = {},{},{}
    for seed in CFG['seeds']:
        for arm in CFG['arms']:
            name = f'{seed}_{arm}'
            net,meta,w = load(seed,arm,clean,crf,sets['crf32'])
            print('decoder',name,round(time.monotonic()-start,1),flush=True)
            with torch.inference_mode():
                x,dc = transform(net,clean,w,ids,set(sets['clean_crf32']))
                y,dp = transform(net,crf,w,cids,set(sets['crf32']))
            check(model_hash(net)==meta['state'],'frozen prefix')
            decoded[name] = dict(clean=dc,crf32=dp,model=meta,projection=w.tolist())
            for k,dim in [('cov',504),('both',896)]:
                tag = name+'_'+k
                xt = np.ascontiguousarray(x[:,:dim])
                model,info = b.fit(xt[train],target)
                info['gradient'] = b.verify_fit(xt[train],target,model)
                weights[tag] = [t.tolist() for t in model]
                orig = b.score(xt,model)
                new = b.score(np.ascontiguousarray(y[:,:dim]),model)
                cuts = b.cutoffs(orig[cal])
                q = summary[tag] = dict(fit=info)
                for view,(ix,labels,bins) in panels.items():
                    z = orig if view=='clean' else new
                    predictions[tag+'_'+view] = z
                    q[view] = b.report(z[ix],labels,bins,cuts)
                print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                           for j in ('clean','crf32')],flush=True)
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,payload in [('summary',summary),('models',weights),('decoder',decoded)]:
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==12,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,
        protocol=sha(main.DOC/'TAP.md'),settings=sha(main.DOC/'tap.json'),
        elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
