"""Write local contrast about a neutral level; read out same-site and lagged spiking."""
import time
import numpy as np
import torch
import match_bank2 as prev
from match_bank2 import b, main, checks, pin, read, sha, check, free, DATA, lock_new, swap

CFG = read(main.DOC/'bank3.json')
OUT = main.OUT/CFG['run']


def write(x,mode):
    if mode=='base':
        return x/(1+x)
    if mode=='local':
        ref = torch.nn.functional.avg_pool2d(x.flatten(0,1),3,stride=1,padding=1,
                count_include_pad=False).reshape_as(x)
    elif mode=='relative':
        ref = x.mean((3,4),keepdim=True)
    elif mode=='delta':
        ref = x.roll(1,1)
        ref[:,1] = x[:,1]
        ref[:,2,[4,6]] = x[:,2,[4,6]]
    else:
        raise ValueError(mode)
    a = .5+.5*(x-ref)/(x+ref+CFG['noise_floor'])
    a[:,0] = 0
    a[:,1,[4,6]] = 0
    return a


def encode(x,mode,act):
    levels = prev.code(write(x,mode),act)
    scale = (levels.var((-1,-2),unbiased=False,keepdim=True)+CFG['corr_floor']**2).sqrt()
    cov = b.extract(levels)[1]
    corr = b.extract(levels/scale)[1][:,112:]
    return torch.cat((cov,corr),1)


def transform(pack,ids,mode,act):
    check(ids==[r['sample_id'] for r in pack['rows']], 'cache ID order')
    return np.vstack([encode(batch.double(),mode,act).numpy() for batch in pack['residual'].split(128)])


def run():
    start = time.monotonic()
    v = main.version()
    check(sha(b.OUT/'receipt.json')==CFG['base'] and sha(prev.OUT/'receipt.json')==CFG['parent'] and
          read(prev.OUT/'receipt.json')['files']['scores']==sha(prev.OUT/'scores.npz'),'bank2 seals')
    check(CFG['levels']==prev.CONF['level_max'] and CFG['leak']==prev.CONF['leak'],'dynamics')
    torch.set_num_threads(3)
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
                 for key in ('clean','crf32')]
    cal = checks.align(ids,sets['calibration'])
    panels = b.panels(rows,sets,ids,cids,edges)
    predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,weights = {},{}
    for mode in CFG['write']:
        for act in CFG['modes']:
            x = transform(clean,ids,mode,act)
            y = transform(crf,cids,mode,act)
            for k in CFG['readout']:
                tag = '_'.join([mode,act,k])
                cols = dict(cov=np.r_[:504],corr=np.r_[:112,504:896],both=np.r_[:896])[k]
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
                    if mode=='base' and k=='cov':
                        with np.load(prev.OUT/'scores.npz',allow_pickle=False) as old:
                            check(np.max(np.abs(z-old['shared_'+act+'_joint_'+view]))<1e-8,'anchor')
                print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                           for j in ('clean','crf32')],flush=True)
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,payload in [('summary',summary),('models',weights)]:
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==36,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,
        protocol=sha(main.DOC/'BANK3.md'),settings=sha(main.DOC/'bank3.json'),
        elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
