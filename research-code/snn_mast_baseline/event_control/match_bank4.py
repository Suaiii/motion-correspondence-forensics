"""Four microsteps, fixed five-level output; distinguish carried count and phase evidence."""
import time
import numpy as np
import torch
import match_bank3 as prev
from match_bank3 import b, main, checks, pin, read, sha, check, free, DATA, lock_new, swap

CFG = read(main.DOC/'bank4.json')
OUT = main.OUT/CFG['run']


def ticks(a,act):
    n,cap = CFG['ticks'],CFG['per_tick']
    r = 0.
    out = []
    for z in a.unbind(1):
        r = (CFG['leak'] if act=='D' else 0)*r
        total = r+n*cap*z
        values = []
        for _ in range(n):
            u = r+cap*z
            count = (u if act=='F' else (u+.5).floor()).clamp(0,cap)
            r = u-count
            values.append(count)
        pulses = torch.stack(values,0)
        target = total if act=='F' else (total+.5).floor().clamp(0,n*cap)
        check(torch.equal(target,pulses.sum(0)),'count equivalence')
        out.append(pulses/cap)
    return torch.stack(out,2)


def extract(a,act):
    p = ticks(a,act)
    s = p.mean(0)
    v = (s.var((-1,-2),unbiased=False,keepdim=True)+CFG['corr_floor']**2).sqrt()
    count = torch.cat((b.extract(s)[1],b.extract(s/v)[1][:,112:]),1)
    def deviation(z):
        return sum(b.extract(t-s)[1][:,112:] for t in z)/len(z)
    nested = torch.stack([(s*len(p)-i).clamp(0,1) for i in range(len(p))])
    check(torch.allclose(nested.mean(0),s,rtol=0,atol=1e-14),'nested counts')
    return torch.cat((count,deviation(p),deviation(nested)),1)


def transform(pack,ids,act):
    check(ids==[r['sample_id'] for r in pack['rows']], 'cache ID order')
    return np.vstack([extract(prev.write(t.double(),'base'),act).numpy() for t in pack['residual'].split(72)])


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
    for act in CFG['mode']:
        x = transform(clean,ids,act)
        y = transform(crf,cids,act)
        for k in CFG['readout']:
            tag = act+'_'+k
            cols = dict(count=np.r_[:896],phase=np.r_[:1288],nested=np.r_[:896,1288:1680])[k]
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
                if act=='F' and k in ('count','phase'):
                    with np.load(prev.OUT/'scores.npz',allow_pickle=False) as old:
                        check(np.max(np.abs(z-old['base_F_both_'+view]))<1e-8,'anchor')
            print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                       for j in ('clean','crf32')],flush=True)
    files = {'scores':swap.save(OUT/'scores.npz',predictions)}
    for key,payload in [('summary',summary),('models',weights)]:
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==9,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,
        protocol=sha(main.DOC/'BANK4.md'),settings=sha(main.DOC/'bank4.json'),
        bank3_parent=sha(prev.OUT/'receipt.json'),count_checked=(len(ids)+len(cids))*8*7*196*3,
        elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
