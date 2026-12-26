"""Spike-sequence controls taken before inter-frame coincidences are computed."""
import time
import numpy as np
import torch
import match_bank4 as base
import match_relay as relay
import match_pair as pair
from match_bank4 import b, main, checks, pin, read, sha, check, free, DATA, lock_new, swap

CFG = read(main.DOC/'trace.json')
OUT = main.OUT/CFG['run']


def moments(a,r):
    p = (a @ r.transpose(-1,-2) / a.shape[-1]).flatten(2)
    return torch.cat((p.mean(1),p.std(1,unbiased=False)),1)


def history(a):
    total, mass = 0.,0.
    mem = []
    for t in a[:,:-1].unbind(1):
        total = t+CFG['decay']*total
        mass = 1+CFG['decay']*mass
        mem.append(total/mass)
    hist = torch.stack(mem,1)
    fresh = a[:,1:]-hist
    return torch.cat((moments(fresh,fresh),moments(fresh,hist)),1)


def features(s,order):
    z = s.flatten(3)
    v = z-z.mean(3,keepdim=True)
    unit = (z.var(3,keepdim=True,unbiased=False)+.02**2).sqrt()
    count = torch.cat((b.extract(s)[1],b.extract((z/unit).view_as(s))[1][:,112:]),1)
    perm,unordered = count.clone(),count.clone()
    i,j = (~torch.eye(6,dtype=torch.bool)).nonzero(as_tuple=True)
    trace,control = [count],[perm]
    for start,g in [(210,v),(602,v/unit)]:
        a = g[:,2:]
        scramble = a[torch.arange(a.size(0))[:,None],order]
        check((moments(a[:,:-1],a[:,1:])-count[:,start:start+98]).abs().max()<1e-10,'lag indices')
        perm[:,start:start+98] = moments(scramble[:,:-1],scramble[:,1:])
        unordered[:,start:start+98] = moments(a[:,i],a[:,j])
        trace.append(history(a))
        control.append(history(scramble))
    static = torch.cat((count[:,:210],count[:,308:602],count[:,700:]),1)
    return torch.cat((count,perm,unordered,static,*trace[1:],*control[1:]),1)


def levels(x,arm):
    a = x/(1+x)
    if arm=='F':
        return a
    q = 0.
    spikes = []
    for t in (a*16).unbind(1):
        u = t+(.5 if arm=='D' else 0)*q
        n = (u+.5).floor().clamp(0,16)
        q = u-n
        spikes.append(n/16)
    return torch.stack(spikes,1)


def transform(pack,ids,arm):
    check(ids==[r['sample_id'] for r in pack['rows']],'order')
    perm = relay.order(ids,CFG['permutation'])
    result = []
    for batch,p in zip(pack['residual'].split(72),perm.split(72),strict=True):
        result.append(features(levels(batch.double(),arm),p).numpy())
    return np.vstack(result)


def screen(summary,intervals,config):
    p,r = config['primary'],config['base']
    q = config['criteria']
    def gap(v,m):
        return summary[p][v][m]-summary[r][v][m]
    gains = intervals[p+'-'+r]['crf32']['recall']
    return dict(clean=gap('clean','recall')>=q['clean'],crf32=gap('crf32','recall')>=q['crf'],
        equal=gap('crf32','eq')>0,level=max(summary[p][v]['fpr'] for v in config['views'])<=q['limit'],
        excess=max(gap(v,'fpr') for v in config['views'])<=q['excess']+1e-12,
        low=gap('clean','low')<=q['low_change'],sources=sum(v>0 for v in gains['source'].values())>=q['positive'],
        leave=min(gains['without_source'].values())>0)


def assess(pred,summary,rows,sets,contrasts,config):
    books = {}
    for tag in dict.fromkeys(k for p in contrasts for k in p):
        books[tag] = pair.combine({v:dict(zip(pred[idx],pred[tag+'_'+v],strict=True))
                    for v,idx in zip(config['views'],['ids','cids'])})
    compare = {a+'-'+c:{a:1,c:-1} for a,c in contrasts}
    check(config['resamples']==main.SPEC['resamples'],'bootstrap draws')
    intervals = pair.trim(pair.ev.intervals(books,pair.ev.resampling(rows,sets,config['rng']),compare),[])
    for tag in books:
        for v in config['views']:
            check(all(abs(intervals[tag][v][k]['point']-summary[tag][v][k])<1e-12
                      for k in ('recall','fpr')),'resample check')
    return intervals,screen(summary,intervals,config)


def run():
    start = time.monotonic()
    v = main.version()
    torch.set_num_threads(3)
    check(sha(base.OUT/'receipt.json')==CFG['parent'] and
          read(base.OUT/'receipt.json')['files']['scores']==sha(base.OUT/'scores.npz'),'bank4 seal')
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True)
                 for key in CFG['views']]
    cal = checks.align(ids,sets['calibration'])
    panels = b.panels(rows,sets,ids,cids,edges)
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,weights = {},{}
    cols = dict(count=np.r_[:896],perm=np.r_[896:1792],set=np.r_[1792:2688],static=np.r_[2688:3388],
                trace=np.r_[:896,3388:3780],traceperm=np.r_[896:1792,3780:4172])
    for arm in CFG['arms']:
        x = transform(clean,ids,arm)
        y = transform(crf,cids,arm)
        check(x.shape[1]==y.shape[1]==4172,'readout width')
        for k in CFG['readout']+['replay']:
            tag = arm+'_'+k
            idx = cols['perm' if k=='replay' else k]
            xt = np.ascontiguousarray(x[:,idx])
            if k=='replay':
                model = tuple(np.asarray(t) for t in weights[arm+'_count'])
                info = dict(replay=True)
            else:
                model,info = b.fit(xt[train],target)
                info['gradient'] = b.verify_fit(xt[train],target,model)
                weights[tag] = [t.tolist() for t in model]
            orig = b.score(xt,model)
            new = b.score(np.ascontiguousarray(y[:,idx]),model)
            cuts = b.cutoffs((pred[arm+'_count_clean'] if k=='replay' else orig)[cal])
            q = summary[tag] = dict(fit=info)
            for view,(ix,labels,bins) in panels.items():
                z = orig if view=='clean' else new
                pred[tag+'_'+view] = z
                q[view] = b.report(z[ix],labels,bins,cuts)
                if k=='count':
                    with np.load(base.OUT/'scores.npz',allow_pickle=False) as old:
                        check(np.max(np.abs(z-old[tag+'_'+view]))<1e-8,'anchor')
            print(tag,[[round(q[j][i],4) for i in ('recall','fpr','low','eq','auc')]
                       for j in CFG['views']],flush=True)
        del x,y
    contrasts = [('D_trace',k) for k in ['D_count','D_traceperm','F_trace','Z_trace']]
    contrasts += [(arm+'_count',arm+'_'+k) for arm in CFG['arms'] for k in ['perm','set','static']]
    intervals,tests = assess(pred,summary,rows,sets,contrasts,CFG)
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,payload in dict(summary=summary,models=weights,estimates=intervals).items():
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==21,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'TRACE.md'),settings=sha(main.DOC/'trace.json'),
        bank4_parent=CFG['parent'],elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
