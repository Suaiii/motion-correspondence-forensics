"""CPU experiment on trainable, label-isolated, six-step coincidence sequences."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import time
import numpy as np
import torch
from torch.nn import functional as F
import match_pair as pair
import match_relay as relay
import match_predict as deploy
from match_pair import ev, paired, main, b, name, SEEDS, REAL, HELD, SOURCES, free, check, sha, pin, read, lock_new
from common import atomic
import engine
from cache import Cache
from rates import cutoffs
import swap

CFG = read(main.DOC/'relay.json')
DEST = main.OUT/CFG['run']
C = CFG['train']


def identity():
    info = main.version()
    check(CFG['seeds']==SEEDS and CFG['source']==sha(main.OUT/'bank4/receipt.json') and
          CFG['resamples']==main.SPEC['resamples'] and all(main.CFG[k]==C[k] for k in ('epochs','steps','batch')),
          'relay protocol')
    return dict(**info,protocol=sha(main.DOC/'RELAY.md'),settings=sha(main.DOC/'relay.json'),
                kernel=sha(swap.HERE/'match_relay.py'))


def prepare():
    rows,sets,ids,cids,train,target,edges = b.checks.sources()[:7]
    scores = pair.load_scores('bank4',['D_count','F_count'],rows,sets)
    models = read(main.OUT/'bank4/models.json')
    files = {}
    normalizers = {}
    for key,order in zip(CFG['views'],(ids,cids)):
        data = torch.load(b.DATA/(key+'.pt'),weights_only=True,mmap=True,map_location='cpu')
        check(order==[x['sample_id'] for x in data['rows']],'ordered rows')
        result = dict(sample_id=np.asarray(order),permutation=relay.order(order,CFG['permutation']).numpy())
        for mode in ('D','F'):
            polys,verify = [],[]
            tag = mode+'_count'
            for block in data['residual'].split(128):
                x = block.double()
                level = torch.as_tensor(deploy.spikes(x.numpy())/16.) if mode=='D' else x/(1+x)
                seq,recovered = relay.describe(level)
                polys.append(seq)
                verify.append(recovered.numpy())
            design = torch.cat(polys)
            check(design.shape==(len(order),6,CFG['features']),'sequence shape')
            old = b.score(np.vstack(verify),[np.asarray(t) for t in models[tag]])
            err = float(np.max(np.abs(old-paired.take(scores[tag][key],order))))
            check(err<1e-8,('relation definitions',err))
            if key=='clean':
                fit = design[train].flatten(0,1)
                norm = (fit.mean(0),fit.std(0,unbiased=False).clamp_min(CFG['std_floor']))
                normalizers[mode] = norm
                pin(DEST/(mode+'_normalizer.json'),dict(mean=norm[0].tolist(),std=norm[1].tolist()))
            result[mode] = relay.normalize(design,*normalizers[mode]).numpy()
            check(np.isfinite(result[mode]).all(),'finite inputs')
            print('input',mode,key,err,flush=True)
        files[key] = swap.save(DEST/(key+'.npz'),result)
    return files


def train(arm,s,train_x,target,groups):
    torch.manual_seed(s)
    net = relay.Relay('D' if arm=='SS' else arm[1],CFG)
    initial = engine.model_hash(net)
    opt = torch.optim.AdamW(net.parameters(),lr=C['lr'],weight_decay=C['weight_decay'],betas=tuple(C['betas']),foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C['steps'],eta_min=C['min_lr'])
    history = []
    for k,index in enumerate(groups,1):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(net(train_x[index]),target[index])
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(),C['grad_clip'],error_if_nonfinite=True)
        if k==1:
            check(g>0 and net.synapse.weight.grad.norm()>0,'dead synaptic gradient')
        opt.step()
        schedule.step()
        if k==1 or k%188==0:
            history.append([k,float(loss.detach()),float(g)])
    check(k==C['steps'] and all(p.isfinite().all() for p in net.parameters()),'trained weights')
    return net.eval().requires_grad_(False),initial,history


def evaluate(net,x):
    z = []
    events = []
    with torch.inference_mode():
        for part in x.split(256):
            value,act = net(part,True)
            if net.hard:
                check(torch.equal((4*act).round(),4*act),'integer outputs')
            z.append(value)
            events.append(torch.stack([(act>0).float().mean((1,2)),(act==1).float().mean((1,2)),act.mean((1,2))],1))
    return torch.cat(z).numpy(),torch.cat(events).numpy()


def worker(seed,files):
    engine.configure()
    torch.set_num_threads(1)
    source = Cache('clean',tensors=False)
    crf = Cache('crf32',clean=source,tensors=False)
    groups,epochs = engine.plan(source,seed)
    check(epochs==read(main.TRAIN/f'seed{seed}/SD/identity.json')['epoch_order'],'ordered visits')
    data,keys = {},{}
    for key,cache in zip(CFG['views'],[source,crf]):
        path = DEST/(key+'.npz')
        check(sha(path)==files[key],'sequence archive')
        with np.load(path,allow_pickle=False) as z:
            keys[key] = z['sample_id']
            check(keys[key].tolist()==[r['sample_id'] for r in cache.rows],'alignment')
            d = data[key] = {m:torch.from_numpy(z[m]) for m in 'DF'}
            d['S'] = d['D'][torch.arange(len(d['D']))[:,None],torch.from_numpy(z['permutation'])]
    path = DEST/f'seed{seed}'
    path.mkdir(exist_ok=True)
    initial = None
    summary = {}
    scores = dict(ids=keys['clean'],cids=keys['crf32'])
    for arm in CFG['arms']:
        start = time.monotonic()
        net,h,loss = train(arm,seed,data['clean'][arm[0]],source.y,groups)
        check(initial in (None,h),'paired initialization')
        initial = h
        state = engine.model_hash(net)
        p = path/(arm+'.pt')
        if not p.exists():
            atomic(p,lambda f:torch.save(net.state_dict(),f))
        net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
        check(engine.model_hash(net)==state and h!=state,'trained terminal state')
        activity = {}
        for v,cache in zip(CFG['views'],[source,crf]):
            logits,events = evaluate(net,data[v][arm[0]])
            scores[arm+'_'+v] = logits
            check(np.isfinite(logits).all(),'finite')
            activity[v] = events[[r['split']=='development_test' for r in cache.rows]].mean(0,dtype=np.float64).tolist()
        summary[arm] = dict(seed=seed,arm=arm,visits=sum(map(len,groups)),steps=len(groups),
                            initial=h,epoch_order=epochs,state=state,sha256=sha(p),activity=activity,
                            leak=float(net.rho.sigmoid().mean()) if net.carry else 0.,loss_and_gradient=loss,
                            seconds=time.monotonic()-start)
        print(seed,arm,'fit',round(time.monotonic()-start,1),flush=True)
    return dict(models=summary,predictions=swap.save(path/'scores.npz',scores))


def run():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    start = time.monotonic()
    info = identity()
    engine.configure()
    files = prepare()
    pin(DEST/'source.json',dict(**info,inputs=files))
    with ProcessPoolExecutor(max_workers=CFG['cpu_workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {str(seed):pool.submit(worker,seed,files) for seed in SEEDS}
        results = {k:j.result() for k,j in jobs.items()}
    check(info==identity(),'version')
    pin(DEST/'training.json',dict(**info,verified=True,inputs=files,training=results,
        time_s=time.monotonic()-start,free=free(DEST)))
    print('sealed',sha(DEST/'training.json'))


if __name__=='__main__':
    free(main.OUT,2<<30)
    DEST.mkdir(exist_ok=True)
    with lock_new(DEST/'train.lock'):
        run()
