"""CPU screen: a fixed error-carry spiking encoder with linear event readouts."""
import os
import time
from collections import defaultdict
import numpy as np
import torch
import match_run as main
import event_probes as checks
import swap
from common import free, sha, check, pin, read, lock_new
from material import DATA, name
from rates import cutoffs, evaluate, REAL
from refit import fit, score, verify_fit

CFG = read(main.DOC/'bank.json')
OUT = main.ROOT.parent/CFG['run']


def encode(x, mode, discrete):
    if mode=='channel':
        x = x/(x.mean((-2,-1),keepdim=True)+CFG['anchor'])
    else:
        check(mode=='shared','scale')
    cap = CFG['levels']
    e = 0.
    values = []
    for a in (cap*x/(1+x)).unbind(1):
        q = a + CFG['leak']*e
        n = ((q+.5).floor() if discrete else q).clamp(0,cap)
        e = q-n
        values.append(n/cap)
    return torch.stack(values,1)


def extract(spikes):
    s = spikes.flatten(3)
    mu = s.mean(-1)
    rate = torch.cat([mu,s.std(-1,unbiased=False)],2).flatten(1)
    v = s[:,2:]-mu[:,2:,:,None]
    joint = []
    def add(a,b):
        n = a.shape[-1]
        g = (a @ b.transpose(-2,-1)/n).flatten(2)
        joint.extend((g.mean(1),g.std(1,unbiased=False)))
    add(v,v)
    add(v[:,:-1],v[:,1:])
    spatial = v.unflatten(-1,(14,14))
    for dim in (3,4):
        add(spatial.narrow(dim,0,13).flatten(3),spatial.narrow(dim,1,13).flatten(3))
    return rate,torch.cat([rate,*joint],1)


def transform(pack, ids, mode, discrete):
    check(ids==[r['sample_id'] for r in pack['rows']], 'cache index')
    parts = []
    for batch in pack['residual'].split(128):
        y = encode(batch.double(),mode,discrete)
        check(not y[:,0].count_nonzero() and not y[:,1,[4,6]].count_nonzero(),'padding')
        parts.append(extract(y)[1].numpy())
    a = np.vstack(parts)
    check(a.shape==(len(ids),504) and np.isfinite(a).all(),'correlation features')
    return {'rate':np.ascontiguousarray(a[:,:112]),'joint':a}


def panels(rows, sets, ids, cids, edges):
    result = {}
    for v in ('clean','crf32'):
        idx = checks.align(ids if v=='clean' else cids,sets[v])
        labels = np.asarray([name(rows[i]) for i in sets[v]])
        bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in sets[v]]))
        result[v] = idx, labels, bins
    return result


def report(z, labels, bins, cuts):
    from motion import panel, brief
    q = evaluate(z,labels,cuts)
    q['within'] = brief(panel(z,labels,bins,cuts[0]))['within']
    for tag,mask in [('low',(labels==REAL)&(bins==0)),('other',(labels==REAL)&(bins!=0))]:
        q[tag+'_n'] = int(mask.sum())
        q[tag+'_fp'] = int((z[mask]>cuts[0]).sum())
        q[tag] = q[tag+'_fp']/q[tag+'_n']
    return q


def run():
    start = time.monotonic()
    v = main.version()
    check(CFG['source']==main.ROOT.name and OUT==main.OUT/'bank1','bank identity')
    free(main.OUT,256<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        torch.set_num_threads(3)
        check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
        rows, sets, ids, cids, train, target, edges = checks.sources()[:7]
        clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
                     for key in ('clean','crf32')]
        cal = checks.align(ids,sets['calibration'])
        p = panels(rows,sets,ids,cids,edges)
        predictions = dict(ids=np.asarray(ids),cids=np.asarray(cids))
        models,summary = {},{}
        for mode in CFG['input']:
            for act in CFG['activation']:
                x = transform(clean,ids,mode,act=='D')
                y = transform(crf,cids,mode,act=='D')
                for key in CFG['readout']:
                    tag = '_'.join([mode,act,key])
                    model, info = fit(x[key][train],target)
                    info['gradient'] = verify_fit(x[key][train],target,model)
                    a,b = score(x[key],model), score(y[key],model)
                    cuts = cutoffs(a[cal])
                    models[tag] = [t.tolist() for t in model]
                    predictions[tag+'_clean'] = a
                    predictions[tag+'_crf32'] = b
                    q = summary[tag] = dict(fit=info)
                    for view,(ix,labels,bins) in p.items():
                        z = (a if view=='clean' else b)[ix]
                        q[view] = report(z,labels,bins,cuts)
                    print(tag,[[round(q[j][k],4) for k in ('recall','fpr','low','eq','auc')]
                               for j in ('clean','crf32')],flush=True)
        pin(OUT/'summary.json',summary)
        pin(OUT/'models.json',models)
        scores = swap.save(OUT/'scores.npz',predictions)
        check(main.version()==v and len(summary)==8,'finished')
        pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],summary=sha(OUT/'summary.json'),
            model=sha(OUT/'models.json'),scores=scores,protocol=sha(main.DOC/'BANK.md'),
            settings=sha(main.DOC/'bank.json'),elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))


if __name__=='__main__':
    run()
