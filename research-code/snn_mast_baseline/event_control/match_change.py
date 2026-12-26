"""Send integer increments past a deadband. Compare hard gating, nearest levels and analog."""
import time
import numpy as np
import torch
import match_bank4 as base
from match_bank4 import b, main, checks, pin, read, sha, check, free, DATA, lock_new, swap

CFG = read(main.DOC/'change.json')
OUT = main.OUT/CFG['run']


def fire(x,act,n):
    s = 0.
    deltas = []
    for a in (x/(1+x)).unbind(1):
        u = a-s
        if act=='D':
            v = (u*n).trunc()/n
        elif act=='R':
            v = (a*n+.5).floor()/n-s
        elif act=='H':
            v = u*(u.abs()>=1/n)
        elif act=='F':
            v = u
        else:
            raise ValueError(act)
        s = s+v
        deltas.append(v)
    d = torch.stack(deltas,1)
    return d,d.cumsum(1)


def event_readout(d):
    # Use only transitions between fully defined frames. Dropping t=0 before
    # the standard extractor makes its valid span t=3..7 in the original clip.
    z = d[:,1:].clone()
    z[:,:2] = 0
    return b.extract(z)[1]


def transform(pack,ids,act,n):
    check(ids==[r['sample_id'] for r in pack['rows']],'row identity')
    blocks = []
    active = 0.
    for x in pack['residual'].split(112):
        d,s = fire(x.double(),act,n)
        scale = (s.var((-1,-2),unbiased=False,keepdim=True)+.02**2).sqrt()
        blocks.append(torch.cat((b.extract(s)[1],b.extract(s/scale)[1][:,112:],event_readout(d)),1).numpy())
        v = d[:,3:]
        active += torch.stack([f.sum((0,1,3,4),dtype=torch.float64) for f in (v!=0,v.abs())])
    return np.vstack(blocks),(active/(len(ids)*5*196)).tolist()


def run():
    start = time.monotonic()
    v = main.version()
    torch.set_num_threads(4)
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
                 for key in ('clean','crf32')]
    cal = checks.align(ids,sets['calibration'])
    panels = b.panels(rows,sets,ids,cids,edges)
    predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,weights = {},{}
    active = {}
    for n,act in [(n,k) for n in CFG['release'] for k in CFG['neurons'] if k!='F' or n==16]:
        x,ac = transform(clean,ids,act,n)
        y,ap = transform(crf,cids,act,n)
        active[act+str(n)] = dict(clean=ac,crf32=ap)
        for k in CFG['readout']:
            tag = act+str(n)+'_'+k
            cols = dict(level=np.r_[:896],joined=np.r_[:1386])[k]
            xt = np.ascontiguousarray(x[:,cols])
            model,info = b.fit(xt[train],target)
            info['gradient'] = b.verify_fit(xt[train],target,model)
            weights[tag] = [t.tolist() for t in model]
            orig = b.score(xt,model)
            new = b.score(np.ascontiguousarray(y[:,cols]),model)
            cuts = b.cutoffs(orig[cal])
            q = summary[tag] = dict(fit=info)
            for view,(ix,labels,bins) in panels.items():
                z = orig if view=='clean' else new
                predictions[tag+'_'+view] = z
                q[view] = b.report(z[ix],labels,bins,cuts)
                if act in ('F','R') and n==16 and k=='level':
                    with np.load(base.OUT/'scores.npz',allow_pickle=False) as old:
                        check(np.max(np.abs(z-old[('F' if act=='F' else 'Z')+'_count_'+view]))<1e-8,'anchor')
            print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                       for j in ('clean','crf32')],flush=True)
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,payload in [('summary',summary),('models',weights)]:
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==14,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,
        protocol=sha(main.DOC/'CHANGE.md'),settings=sha(main.DOC/'change.json'),
        bank4_parent=sha(base.OUT/'receipt.json'),activity=active,
        elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
