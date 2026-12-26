"""Clean-only tuning of event writes, residual leak, prediction and a common head."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import time
import torch
import numpy as np
import match_balance as bal
import match_neuron as neurons
from match_relay_fit import engine,Cache,atomic
from match_trace import b,main,checks,pin,read,sha,check,free,lock_new,swap,pair

CFG = read(main.DOC/'learn.json')
OUT = main.OUT/CFG['run']
T = CFG['train']


def identity():
    v = main.version()
    rec = read(bal.OUT/'receipt.json')
    check(rec['verified'] and rec['files']['models']==sha(bal.OUT/'models.json') and
          rec['trace']==sha(bal.tr.OUT/'receipt.json')==CFG['source'] and
          CFG['seeds']==main.SPEC['seeds'] and T['mode']=='rare' and CFG['readout']=='trace' and
          all(T[k]==main.CFG[k] for k in ['steps','epochs','batch']),'preconditions')
    return dict(**v,protocol=sha(main.DOC/'LEARN.md'),settings=sha(main.DOC/'learn.json'),
                kernel=sha(swap.HERE/'match_neuron.py'),bank=sha(bal.OUT/'receipt.json'))


def objective(net,x,y,weight):
    z = net(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z,y,weight=weight)
    return loss+.5*T['penalty']*net.beta[:-1].square().sum()+T['anchor']*net.params.square().mean()


def train(net,source,w,groups,tag):
    opt = torch.optim.Adam([{'params':[net.params],'lr':T['lr']},{'params':[net.beta],'lr':T['head_lr']}],
                           foreach=False)
    low = T['min_ratio']
    fun = lambda k:low+(1-low)*.5*(1+np.cos(np.pi*k/T['steps']))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt,fun)
    initial = engine.model_hash(net)
    t0 = time.monotonic()
    log = []
    for step,idx in enumerate(groups,1):
        opt.zero_grad(set_to_none=True)
        loss = objective(net,source.x[idx].double(),source.y[idx].double(),w[idx])
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(),T['gradient_limit'],error_if_nonfinite=True)
        if step==1 or step%188==0:
            param_grad = net.params.grad.norm(dim=1).tolist() if net.arm!='K' else [0.]*3
            if step==1:
                check(g>0 and (net.arm!='D' or min(param_grad)>0),'no encoder gradients')
            log.append(dict(step=step,loss=float(loss.detach()),gradient=float(g),dynamics=param_grad,
                            elapsed=time.monotonic()-t0))
            if step in (1,940,1880):
                print(tag,step,round(log[-1]['loss'],4),round(log[-1]['elapsed'],1),flush=True)
        opt.step()
        schedule.step()
    state = engine.model_hash(net)
    check(step==T['steps'] and initial!=state and all(p.isfinite().all() for p in net.parameters()),'state')
    check((net.params.detach().abs().sum()==0).item()==(net.arm=='K'),'frozen encoder')
    return dict(initial=initial,state=state,steps=step,visits=sum(map(len,groups)),training=log,
                factors=net.factors().detach().tolist(),seconds=time.monotonic()-t0)


@torch.no_grad()
def extract(net,cache):
    batches = []
    for x in cache.x.split(96):
        z,features,spikes = net(x.double(),True)
        if net.arm!='F':
            check(torch.equal((16*spikes).round(),16*spikes),'integer levels')
        active = spikes[:,2:]
        def summarize(v):
            return v.mean((1,3,4),dtype=torch.double)
        stats = torch.stack([summarize(active>0),summarize(active==1),summarize(active)],1)
        batches.append([z,features,stats])
    pred,x,events = [torch.cat(parts).numpy() for parts in zip(*batches)]
    check(np.isfinite(pred).all() and x.shape==(len(cache.rows),CFG['cols']),'readout')
    return pred,x,events[[q['split']=='development_test' for q in cache.rows]].mean(0).tolist()


def worker(seed,weights):
    engine.configure()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    source = Cache('clean')
    crf = Cache('crf32',clean=source)
    groups,epochs = engine.plan(source,seed)
    check(epochs==read(main.TRAIN/f'seed{seed}/SD/identity.json')['epoch_order'],'ordered visits')
    folder = OUT/f'seed{seed}'
    folder.mkdir(exist_ok=True)
    train_mask = np.asarray([q['split']=='train' for q in source.rows])
    check(np.array_equal(np.where(train_mask)[0],np.sort(source.train.numpy())),'training population')
    w = torch.zeros(len(train_mask),dtype=torch.double)
    w[train_mask] = torch.from_numpy(weights)
    models = read(bal.OUT/'models.json')
    info = {}
    for arm in CFG['arms']:
        root = folder/arm
        root.mkdir(exist_ok=True)
        stamp = root/'release.json'
        if stamp.is_file():
            rec = read(stamp)
            check(rec['version']==identity() and rec['seed']==seed and rec['arm']==arm and
                  rec['epoch_order']==epochs and all(sha(root/k)==h for k,h in rec['files'].items()),'resume')
            info[arm] = sha(stamp)
            continue
        name = ('D' if arm=='K' else arm)+'_trace_rare'
        net = neurons.Neurons(arm,models[name])
        history = train(net,source,w,groups,f'{seed}/{arm}')
        net.eval().requires_grad_(False)
        path = root/'weights.pt'
        if not path.exists():
            atomic(path,lambda f:torch.save(net.state_dict(),f))
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        check(engine.model_hash(net)==history['state'],'state readback')
        scores,activity = {},{}
        for cache,field in [(source,'ids'),(crf,'cids')]:
            v = cache.view
            pred,x,activity[v] = extract(net,cache)
            if v=='clean':
                model,metrics = bal.solve(x[train_mask],source.y[train_mask].double().numpy(),weights)
                pin(root/'linear.json',[t.tolist() for t in model])
            scores[field] = np.asarray([q['sample_id'] for q in cache.rows])
            scores['joint_'+v] = pred
            scores['refit_'+v] = b.score(x,model)
            if arm=='K':
                with np.load(bal.OUT/'scores.npz',allow_pickle=False) as z:
                    check(np.array_equal(z[field],scores[field]) and
                         np.max(abs(z[name+'_'+v]-scores['refit_'+v]))<1e-6,'frozen baseline')
            cache.unchanged()
        files = {'weights.pt':sha(path),'linear.json':sha(root/'linear.json'),
                 'scores.npz':swap.save(root/'scores.npz',scores)}
        pin(stamp,dict(version=identity(),seed=seed,arm=arm,epoch_order=epochs,files=files,
                      activity=activity,refit=metrics,**history))
        info[arm] = sha(stamp)
        print('released',seed,arm,flush=True)
    return info


def run():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    start = time.monotonic()
    info = identity()
    rows,sets,ids,cids,train_mask,target,edges = checks.sources()[:7]
    bins = np.searchsorted(edges,np.asarray([rows[i]['mean_motion'] for i in ids])[train_mask])
    weights,meta = bal.weights(target,bins,T['mode'])
    check(meta==read(bal.OUT/'receipt.json')['weights'][T['mode']],'loss weights')
    pin(OUT/'source.json',dict(**info,weights=meta))
    with ProcessPoolExecutor(max_workers=T['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {str(s):pool.submit(worker,s,weights) for s in CFG['seeds']}
        results = {k:j.result() for k,j in jobs.items()}
    check(info==identity(),'version')
    pin(OUT/'training.json',dict(**info,verified=True,training=results,elapsed_s=time.monotonic()-start,
                                source=sha(OUT/'source.json'),free=free(OUT)))
    print('sealed',sha(OUT/'training.json'))


if __name__=='__main__':
    free(main.OUT,512<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'training.lock'):
        run()
