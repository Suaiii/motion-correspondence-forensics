"""Change only the training loss to remove between-label motion imbalance."""
import time
import numpy as np
import torch
import match_fusion as fusion
import match_trace as tr
from match_trace import base,b,main,checks,pin,read,sha,check,free,DATA,lock_new,swap,pair
from match_pair import ev,paired,name,HELD,REAL

CFG = read(main.DOC/'balance.json')
OUT = main.OUT/CFG['run']


def weights(target,bins,mode):
    label = target.astype(int)
    counts = np.asarray([np.bincount(bins[label==j],minlength=10) for j in (0,1)])
    w = np.ones_like(target)
    if mode=='overlap':
        w = counts[1-label,bins]/counts.sum(0)[bins]
        w = w/w.mean()
    elif mode=='rare':
        real = label==0
        size = np.where(bins[real]==0,counts[0,0],counts[0,1:].sum())
        w[real] = size**-.5
        w[real] /= w[real].mean()
    else:
        check(mode=='uniform','unknown weights')
    totals = np.asarray([np.bincount(bins[label==j],weights=w[label==j],minlength=10) for j in (0,1)])
    check(np.allclose(totals.sum(1),6000) and (mode!='overlap' or np.allclose(totals[0],totals[1])), 'reweight')
    return w,dict(counts=counts.tolist(),weighted=totals.tolist(),max=float(w.max()),min=float(w.min()),
                  ess=float(w.sum()**2/(w@w)))


def solve(x,y,w):
    mean,sd = x.mean(0),x.std(0).clip(1e-6)
    a = np.column_stack(((x-mean)/sd,np.ones(len(x))))
    reg = np.r_[np.full(x.shape[1],CFG['lambda']),0.]
    beta = np.zeros(a.shape[1])
    w = w/len(w)
    def loss(c):
        v = a@c
        return w@(np.logaddexp(0.,v)-y*v)+.5*reg@(c*c)
    for i in range(50):
        p = np.exp(-np.logaddexp(0.,-a@beta))
        g = a.T@(w*(p-y))+reg*beta
        if np.max(abs(g))<1e-9:
            break
        h = (a.T*(w*p*(1.-p)))@a+np.diag(reg)
        step = np.linalg.solve(h,g)
        mult,old = 1.,loss(beta)
        while loss(beta-mult*step)>old-1e-4*mult*g@step+1e-14:
            mult *= .5
            check(mult>1e-10,'Newton convergence')
        beta -= mult*step
    z = torch.tensor(beta,requires_grad=True)
    d = torch.from_numpy(a)@z
    ll = torch.nn.functional.binary_cross_entropy_with_logits(d,torch.from_numpy(y),weight=torch.from_numpy(w),reduction='sum')
    (ll+.0005*z[:-1].square().sum()).backward()
    err = float(z.grad.abs().max())
    check(err<1e-8,'stationarity')
    return (mean,sd,beta),dict(loss=float(loss(beta)),iterations=i,gradient=err)


def transform(pack,ids,arm):
    check(ids==[r['sample_id'] for r in pack['rows']],'order')
    out = []
    for batch in pack['residual'].split(112):
        s = tr.levels(batch.double(),arm)
        z = s.flatten(3)
        center = z-z.mean(3,keepdim=True)
        unit = (z.var(3,keepdim=True,unbiased=False)+.02**2).sqrt()
        out.append(torch.cat((b.extract(s)[1],b.extract((z/unit).view_as(s))[1][:,112:],
                    tr.history(center[:,2:]),tr.history((center/unit)[:,2:])),1).numpy())
    return np.vstack(out)


def intervals(books,design,ref,contrasts,sem=None):
    data = {}
    for k in dict.fromkeys([ref]+[i for p in contrasts for i in p]):
        q = pair.combine(books[k])
        data[k] = fusion.bootstrap(sem,q,design) if sem is not None and k!=ref else ev.draws(q,design)
    results = {}
    for k,t in {**data,**{a+'-'+b0:data[a]-data[b0] for a,b0 in contrasts}}.items():
        results[k] = {v:fusion.summarize(x,design[2],design[0]) for v,x in zip(
                 ['clean','crf32','crf32_minus_clean'],(t[0],t[1],t[1]-t[0]))}
    return pair.trim(results,[])


def diagnosis(summary,ci,fused=False):
    top = CFG['primary']
    ref = 'semantic' if fused else CFG['base']
    def gap(v,m):
        return summary[top][v][m]-summary[ref][v][m]
    gains = ci[top+'-'+ref]['crf32']['recall']
    limits = CFG['criteria']
    tests = dict(clean=gap('clean','recall')>=limits['clean'],
        crf32=gap('crf32','recall')>=(.02 if fused else limits['crf']),
        level=max(summary[top][v]['fpr'] for v in CFG['views'])<=limits['limit'],
        excess=max(gap(v,'fpr') for v in CFG['views'])<=limits['excess']+1e-12,
        low=gap('clean','low')<=(0 if fused else limits['low_change'])+1e-12)
    if fused:
        tests.update(equal=gap('crf32','eq')>0,recal=gains['recalibrated'][0]>0)
    else:
        tests.update(equal=min(gap(v,'eq') for v in CFG['views'])>=-.01)
    return dict(passed=all(tests.values()),tests=tests,positive=sum(v>0 for v in gains['source'].values()),
        min_leave=min(gains['without_source'].values()))


def run():
    start = time.monotonic()
    v = main.version()
    torch.set_num_threads(3)
    check(sha(base.OUT/'receipt.json')==CFG['parent'] and sha(fusion.DEST/'receipt.json')==CFG['fusion']
          and CFG['semantic_weight']==fusion.CFG['semantic_weight']==.5 and CFG['rank']==fusion.CFG['rank']==51
          and CFG['resamples']==main.SPEC['resamples'],'preconditions')
    rows,sets,ids,cids,train,target,edges = checks.sources()[:7]
    clean,crf = [torch.load(DATA/(key+'.pt'),weights_only=True,map_location='cpu',mmap=True) for key in CFG['views']]
    refs,seals = paired.load_refs(rows,clean,sets,ev.VIEWS)
    sem = {k:refs[k]['semantic'] for k in CFG['views']}
    panels = b.panels(rows,sets,ids,cids,edges)
    info = {k:(arr[1],arr[2]) for k,arr in panels.items()}
    pred = dict(ids=np.asarray(ids),cids=np.asarray(cids))
    summary,models,books = {},{},{}
    fused = {'semantic':pair.describe(sem,sets,info)}
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train])
    masks = {k:weights(target,bins,k) for k in CFG['weight']}
    anchor = pair.load_scores('trace1',[a+'_'+r for a in CFG['arms'] for r in CFG['readout']],rows,sets)
    for arm in CFG['arms']:
        x,y = transform(clean,ids,arm),transform(crf,cids,arm)
        for head in CFG['readout']:
            nr = 896 if head=='count' else 1288
            xt = np.ascontiguousarray(x[:,:nr])
            for k,(w,_) in masks.items():
                tag = arm+'_'+head+'_'+k
                model,fit = solve(xt[train],target,w)
                models[tag] = [t.tolist() for t in model]
                q = books[tag] = {}
                for key,order,src in zip(CFG['views'],[ids,cids],[xt,y[:,:nr]]):
                    z = b.score(np.ascontiguousarray(src),model)
                    q[key] = dict(zip(order,z,strict=True))
                    pred[tag+'_'+key] = z
                    if k=='uniform':
                        ref = paired.take(anchor[arm+'_'+head][key],order)
                        check(np.max(np.abs(z-ref))<1e-5,'uniform anchor')
                a = summary[tag] = dict(**pair.describe(q,sets,info),fit=fit)
                mix = fusion.combined(sem,q,sets['calibration'])
                d = fused[tag] = pair.describe(mix,sets,info)
                print(tag,[[round(m[j][i],4) for j in CFG['views'] for i in ('recall','eq','fpr','low')]
                          for m in (a,d)],flush=True)
        del x,y
    design = ev.resampling(rows,sets,CFG['rng'])
    p0,p1 = CFG['primary'],CFG['contrast']
    compare = [(p0,CFG['base']),(p1,'D_trace_uniform'),(p1,CFG['base'])]
    compare += [(p,k+p[1:]) for p in (p0,p1) for k in ('F','Z')]
    ci = intervals(books,design,CFG['base'],compare)
    combine = [(p,'semantic') for p in (p0,p1,CFG['base'],'D_trace_uniform')]+compare
    jointly = intervals(dict(**books,semantic=sem),design,'semantic',combine,sem)
    for results,table in [(ci,summary),(jointly,fused)]:
        for k,r in results.items():
            if k in table:
                for view in CFG['views']:
                    check(all(abs(r[view][m]['point']-table[k][view][m])<1e-12
                            for m in ['fpr','recall']),'direct vs paired')
    tests = dict(temporal=diagnosis(summary,ci),fused=diagnosis(fused,jointly,True))
    files = {'scores':swap.save(OUT/'scores.npz',pred)}
    for key,payload in dict(summary=summary,models=models,fused=fused,estimates=ci,paired=jointly).items():
        path = OUT/(key+'.json')
        pin(path,payload)
        files[key] = sha(path)
    check(main.version()==v and len(summary)==18,'version or endpoints')
    pin(OUT/'receipt.json',dict(**v,verified=True,task=CFG['run'],files=files,tests=tests,
        protocol=sha(main.DOC/'BALANCE.md'),settings=sha(main.DOC/'balance.json'),seals=seals,
        bank4_parent=CFG['parent'],trace=sha(tr.OUT/'receipt.json'),fusion=CFG['fusion'],
        weights={k:r[1] for k,r in masks.items()},elapsed_s=time.monotonic()-start,free_bytes=free(OUT)))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'fit.lock'):
        run()
