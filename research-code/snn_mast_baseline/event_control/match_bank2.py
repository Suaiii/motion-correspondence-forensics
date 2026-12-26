"""Channel calibration on clean training events. All alternatives share the same readout."""
import time
import numpy as np
import torch
import match_bank as b
from match_bank import main, checks, pin, read, sha, check, free, DATA, lock_new, swap

CONF = read(main.DOC/'bank2.json')
OUT = main.OUT/CONF['run']


def reference(x,train):
    z = x[torch.from_numpy(train),:,:,::2,::2].numpy().astype(float)
    q = np.stack([np.quantile(z[:,2 if c in (4,6) else 1:,c],CONF['quantiles']) for c in range(7)])
    check(q.shape==(7,3) and np.all(q[:,1]>0),'nonpositive scale')
    return torch.from_numpy(q.T.copy()).reshape(3,1,1,7,1,1)


def write(x,ref,mode):
    if mode=='shared':
        return x/(1+x)
    lo,med,hi = ref
    if mode=='median':
        return x/(x+med)
    check(mode=='logiqr','mapping')
    eps = CONF['epsilon']
    scale = ((hi+eps)/(lo+eps)).log().clamp_min(CONF['iqr_floor'])
    a = (((x+eps)/(med+eps)).log()*np.log(9)/scale).sigmoid()
    return torch.where(x>0,a,0.)


def code(x,act):
    cap = CONF['level_max']
    e, out = 0.,[]
    for a in x.unbind(1):
        u = a*cap + (0 if act=='Z' else CONF['leak'])*e
        s = (u if act=='F' else (u+.5).floor()).clamp(0,cap)
        e = u-s
        out.append(s/cap)
    return torch.stack(out,1)


def transform(pack,ids,mode,ref):
    check(ids==[r['sample_id'] for r in pack['rows']], 'cache ID order')
    blocks = {act:[] for act in CONF['conditions']}
    diag = {act:0. for act in blocks}
    for batch in pack['residual'].split(128):
        a = write(batch.double(),ref,mode)
        for act in blocks:
            y = code(a,act)
            if act=='F':
                check(torch.equal(a,y),'analog recovery')
            v = y[:,2:]
            d = [a[:,2:],v,(a[:,2:]-v).abs()]+[(v*4+.5).floor()==j for j in range(5)]
            diag[act] += torch.stack([f.sum((0,1,3,4),dtype=torch.float64) for f in d])
            blocks[act].append(b.extract(y)[1].numpy())
    return {k:np.vstack(a) for k,a in blocks.items()},{k:(t/(len(ids)*6*196)).tolist() for k,t in diag.items()}


def columns(key):
    start,end = dict(joint=(112,504),same=(112,210),time=(210,308),space=(308,504))[key]
    return np.r_[0:112,start:end]


def run():
    start = time.monotonic()
    v = main.version()
    check(sha(b.OUT/'receipt.json')==CONF['upstream'] and
          read(b.OUT/'receipt.json')['scores']==sha(b.OUT/'scores.npz'),'bank1 seals')
    torch.set_num_threads(4)
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
                 for key in ('clean','crf32')]
    cal = checks.align(ids,sets['calibration'])
    panels = b.panels(rows,sets,ids,cids,edges)
    ref = reference(clean['residual'],train)
    print('training quartiles',ref.squeeze().tolist(),flush=True)
    predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,diag,weights = {},{},{}
    for mode in CONF['modes']:
        x,dc = transform(clean,ids,mode,ref)
        y,dp = transform(crf,cids,mode,ref)
        diag[mode] = dict(clean=dc,crf32=dp)
        for act in CONF['conditions']:
            for k in CONF['readout'] if mode in CONF['full_ablation_modes'] else ['joint']:
                tag = '_'.join([mode,act,k])
                cols = columns(k)
                xt = np.ascontiguousarray(x[act][:,cols])
                model,info = b.fit(xt[train],target)
                info['gradient'] = b.verify_fit(xt[train],target,model)
                weights[tag] = [t.tolist() for t in model]
                orig = b.score(xt,model)
                new = b.score(np.ascontiguousarray(y[act][:,cols]),model)
                cuts = b.cutoffs(orig[cal])
                q = summary[tag] = dict(fit=info)
                for view,(ix,labels,bins) in panels.items():
                    z = orig if view=='clean' else new
                    predictions[tag+'_'+view] = z
                    q[view] = b.report(z[ix],labels,bins,cuts)
                    if mode=='shared' and k=='joint' and act!='Z':
                        with np.load(b.OUT/'scores.npz',allow_pickle=False) as prev:
                            old = prev[tag+'_'+view]
                            check(np.max(np.abs(z-old))<1e-8 and np.array_equal(old>cuts[0],z>cuts[0]),
                                  'parent score mismatch')
                print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                           for j in ('clean','crf32')],flush=True)
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,payload in [('summary',summary),('models',weights),('activity',diag)]:
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==18,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CONF['run'],files=files,
        rows=['write','level','error','bin0','bin1','bin2','bin3','bin4'],ref=ref.squeeze().tolist(),
        protocol=sha(main.DOC/'BANK2.md'),settings=sha(main.DOC/'bank2.json'),
        elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
