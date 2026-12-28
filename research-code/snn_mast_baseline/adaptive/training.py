"""Train and score the pre-registered matrix under one exclusive lock, without SSH."""
from hashlib import sha256
import json
from time import perf_counter, time
import numpy as np
import torch
from torch.nn import functional as F

from setup13 import (CFG, CELLS, DATA, DOC, ROOT, SEEDS, T, VIEWS, atomic, check, folder, free,
                     id_hash, mask, metadata, pin, read, sha, tensor_sha, write)
from common import log
from engine import (cursor, load_checkpoint, model_hash, peak, plan, save_checkpoint,
                    terminal_check)
from expert import build

GPU = torch.device('cuda:0')


class Inputs:
    def __init__(self, view, record):
        self.view = view
        self.path = DATA/(view+'.pt')
        self.stamp = metadata(self.path)
        self.seal = record['views'][view]
        check(sha(self.path)==self.seal['sha256'], 'feature seal')
        cache = torch.load(self.path,weights_only=True,map_location='cpu',mmap=True)
        self.x, self.rows = cache['values'],cache['rows']
        self.ids = [r['sample_id'] for r in self.rows]
        check(len(set(self.ids))==len(self.ids)==self.seal['n'] and id_hash(self.ids)==self.seal['ids'] and
              tensor_sha(self.x)==self.seal['values'] and tensor_sha(cache['mask'])==record['mask'] and
              torch.equal(cache['mask'],mask()) and CFG['input']['channels']==cache['channels']==record['channels']
              and self.x.shape==(len(self.ids),8,13,14,14) and self.x.dtype==torch.float32, 'cache contract')
        self.y = torch.tensor([r['label'] for r in self.rows],dtype=torch.float32)
        ix = sorted(range(len(self.rows)),key=self.ids.__getitem__)
        self.train = torch.tensor([i for i in ix if self.rows[i]['split']=='train'],dtype=torch.long)
        self.predict = torch.tensor([i for i in ix if self.rows[i]['split']!='train'],dtype=torch.long)
        check(len(self.train)==(T['train_n'] if view=='clean' else 0), 'training split')
        self.unchanged()

    def unchanged(self):
        check(metadata(self.path)==self.stamp, 'input changed')

    def batch(self,indices):
        return self.x[indices].to(GPU), self.y[indices].to(GPU)


def optimizer(net):
    rest = [p for name,p in net.named_parameters() if name not in ('log_tau','log_threshold')]
    groups = [dict(params=rest,lr=T['lr'],weight_decay=T['weight_decay'])]
    if net.learn:
        groups.append(dict(params=[net.log_tau,net.log_threshold],lr=T['lr_log_tau_v'],
                           weight_decay=T['weight_decay_log_tau_v']))
    check(sum(p.numel() for g in groups for p in g['params'])==
          sum(p.numel() for p in net.parameters() if p.requires_grad), 'optimizer groups')
    opt = torch.optim.AdamW(groups,betas=tuple(T['betas']),eps=T['eps'],foreach=True)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=T['epochs'])


def step(net, opt, batch, verify=False):
    net.train()
    opt.zero_grad(set_to_none=True)
    x,y = batch
    logits = []
    loss = x.new_zeros(())
    for u,v in zip(x.split(T['micro']), y.split(T['micro']), strict=True):
        pred = net(u)
        bce = F.binary_cross_entropy_with_logits(pred,v,reduction='sum')/len(y)
        bce.backward()
        loss += bce.detach()
        logits.append(pred.detach())
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),T['clip'],error_if_nonfinite=True)
    grads = {}
    if verify:
        names = ['channel_conv.weight','fusion.0.weight','blocks.0.qkv.weight','blocks.7.fc2.weight',
                 'gate.weight','head.weight']
        if net.learn:
            names += ['log_tau','log_threshold']
        params = dict(net.named_parameters())
        grads = {k:params[k].grad.norm().item() for k in names}
        check(all(0<v<float('inf') for v in grads.values()), ('missing gradients',grads))
        check(all((p.grad is not None)==p.requires_grad for p in params.values()), 'train path')
    opt.step()
    check(torch.isfinite(loss).item(), 'nonfinite loss')
    if verify:
        check(all(bool(v.count_nonzero())==net.learn for v in (net.log_tau,net.log_threshold)), 'scalar updates')
    return loss.item(),norm.item(),grads,torch.cat(logits)


def preflight(clean, initial):
    cfg = CFG['checks']['fit_pilot']
    seed = cfg['seed']
    groups,orders = plan(clean,seed,T)
    ix = groups[0]
    check(len(ix)==cfg['examples'] and clean.y[ix].unique().numel()==2,'pilot batch')
    batch = clean.batch(ix)
    pilot = dict(epoch_order=orders, initial=initial, batch_ids=id_hash(clean.ids[i] for i in ix),
                 n=len(ix), positives=int(clean.y[ix].sum()), cells={})
    before = {}
    for cell in CELLS:
        net = build(seed,cell).to(GPU)
        check(model_hash(net)==initial,'pilot initial')
        opt,_ = optimizer(net)
        losses = []
        for n in range(cfg['same_batch_steps'] if cell in cfg['cells'] else 1):
            value,norm,grads,pred = step(net,opt,batch,n==0)
            if n==0:
                before[cell]=pred.cpu()
                report = dict(first_gradients=grads,loss=value,norm=norm,initial_scores=tensor_sha(pred))
            losses.append(value)
            if (n+1)%16==0:
                print('fit check',cell,n+1,value,flush=True)
        if cell in cfg['cells']:
            n = cfg['window']
            report.update(bce=losses,first=float(np.mean(losses[:n])),last=float(np.mean(losses[-n:])))
            check(report['last']<report['first'], ('repeat batch failed',cell,report))
        pilot['cells'][cell] = report
        del opt,net,_
    check(all(torch.equal(before[k],before[k+'K']) for k in cfg['cells']), 'initial K scores')
    write(ROOT/'preflight.json',dict(verified=True,**pilot))
    print('preflight complete',flush=True)


@torch.inference_mode()
def diagnostics(net, clean, ix):
    net.eval()
    check(len(ix)==CFG['checks']['probe_n'], 'diagnostic size')
    counts,blocks,gates = [],[],[]
    scores = []
    for jj in ix.split(T['micro']):
        logit, y, rates, g = net(clean.batch(jj)[0],True)
        valid = net.valid[1:][None,:,:,None,None,None]
        check(not y.masked_select(~valid).count_nonzero(), 'padding leakage')
        def reduce(t):
            return (t*valid).sum((0,1,3,4,5),dtype=torch.float32)
        bins = (y*4+.5).floor()
        counts.append(torch.stack([reduce(y),reduce(y==0),reduce(y==1)]+[reduce(bins==k) for k in range(5)]))
        blocks.append(rates)
        gates.append(torch.stack([g.mean(),(g<=.01).float().mean(),(g>=.99).float().mean()]))
        scores.append(logit)
    freq = torch.stack(counts).sum(0)/(net.valid.sum(0)*len(ix)*net.mult*196)
    active = torch.stack(blocks).mean(0)
    gate = torch.stack(gates).mean(0)
    pred = torch.cat(scores)
    tau,v = net.constants()
    check(all(a.isfinite().all() for a in (freq,active,gate,pred,tau,v)), 'nonfinite probe')
    check(torch.allclose(freq[3:].sum(0),torch.ones_like(v),atol=1e-6), 'event histogram')
    check(freq[0,7:].sum()>0 and ((active[:,3]+active[:,5])>0).all(), 'silent innovation or block')
    check(all(bool(a.count_nonzero())==net.learn for a in (net.log_tau,net.log_threshold)), 'learned or locked')
    grad = {k:p.grad.tolist() for k,p in [('log_tau',net.log_tau),('log_threshold',net.log_threshold)]
            if p.grad is not None}
    return dict(tau=tau.tolist(),v=v.tolist(),max_relative_change=[(tau/2-1).abs().max().item(),
                (v-1).abs().max().item()],last_clipped_gradients=grad,valid_mean_zero_saturation_bins=freq.tolist(),
                blocks_q_k_v_attn_hidden_mlp=active.tolist(),gate_mean_lo_hi=gate.tolist(),
                logit_var=pred.var(correction=0).item(),logit_mean=pred.mean().item(),
                sample_ids=id_hash(clean.ids[i] for i in ix))


@torch.inference_mode()
def restore_probe(net, clean):
    ix = sorted(clean.train.tolist(),key=lambda i:sha256(('lif-audit-v1|'+clean.ids[i]).encode()).digest())
    chosen = sum(([i for i in ix if clean.rows[i]['label']==y][:16] for y in (0,1)),[])
    seal = sha256(json.dumps([clean.ids[i] for i in chosen]).encode()).hexdigest()
    check(seal==read(DOC/'previous_lif.json')['sample_ids_sha256'], 'old training slice')
    net.eval()
    def run():
        scores,events = [],[]
        for ii in torch.tensor(chosen).split(T['micro']):
            z,y,_,_ = net(clean.batch(ii)[0],True)
            scores.append(z)
            events.append(y[:,net.valid[1:]])
        return torch.cat(scores), torch.cat(events)
    a,b = net.log_tau.clone(),net.log_threshold.clone()
    z,y = run()
    net.log_tau.zero_()
    net.log_threshold.zero_()
    ref,base = run()
    net.log_tau.copy_(a)
    net.log_threshold.copy_(b)
    gap = (z-ref).abs()
    return dict(sample_ids_sha256=seal, valid_only=True, logit_sd=z.std(correction=0).item(),
                logit_mae=gap.mean().item(),logit_max_change=gap.max().item(),
                input_mae=(y-base).abs().mean().item(),input_unequal=(y!=base).float().mean().item())


def restore_check(path,identity,net,opt,batch):
    # Checkpoint remains at 50; discard the two trial updates, then require the real 51st to match.
    def trial(model,optimizer):
        loss,norm,_,scores = step(model,optimizer,batch)
        return dict(loss=loss,norm=norm,state=model_hash(model),scores=tensor_sha(scores))
    expected = trial(net,opt)
    other = build(identity['seed'],identity['arm']).to(GPU)
    other_opt,sch = optimizer(other)
    load_checkpoint(path,identity,other,GPU,other_opt,sch,T)
    check(trial(other,other_opt)==expected,'checkpoint restart step diverged')
    return expected


def train(clean, groups, ident, net, stop=None):
    seed,cell = ident['seed'],ident['arm']
    path = folder(seed,cell)
    path.mkdir(exist_ok=True,parents=True)
    pin(path/'identity.json',ident)
    if (path/'trained.json').exists():
        return terminal_check(path,ident,T,deep=True)
    if stop and (path/'pilot.json').exists():
        return
    torch.cuda.reset_peak_memory_stats(GPU)
    net.to(GPU)
    opt,sch = optimizer(net)
    if (path/'latest.json').exists():
        p = load_checkpoint(path,ident,net,GPU,opt,sch,T)
        log(path/'events.jsonl',event='resume',step=p['steps'])
    else:
        p = dict(steps=0,visits=0,tails=0,train_seconds=0.,timed=0.,data_wait=0.,
                 epoch_bce=0.,epochs=[],first_gradients={})
    print('train',seed,cell,'start',p['steps'],'end',stop or T['steps'],flush=True)
    torch.cuda.synchronize()
    for j in range(p['steps'],stop or T['steps']):
        n = j+1
        group = groups[j]
        left = free(ROOT,256<<20)
        when = perf_counter()
        batch = clean.batch(group)
        wait = perf_counter()-when
        loss,norm,grad,scores = step(net,opt,batch,n==1)
        torch.cuda.synchronize()
        elapsed = perf_counter()-when
        p['train_seconds'] += elapsed
        if 11<=n<=50:
            p['timed'] += elapsed
            p['data_wait'] += wait
        if n==1:
            p['first_gradients']=grad
        if n==51 and (path/'pilot.json').exists():
            check(read(path/'pilot.json')['step51']==dict(loss=loss,norm=norm,state=model_hash(net),
                  scores=tensor_sha(scores)), 'actual step 51 mismatch')
        p.update(steps=n, visits=p['visits']+len(group))
        p['epoch_bce'] += loss*len(group)
        tail = n%T['steps_per_epoch']==0
        check(len(group)==(T['tail'] if tail else T['batch']) and p['visits']==cursor(T,n),'step cursor')
        if tail:
            p['tails'] += 1
            obs = diagnostics(net,clean,torch.cat(groups[:2]))
            p['epochs'].append(dict(epoch=p['tails'],mean_bce=p['epoch_bce']/T['train_n'],
                                   lr=sch.get_last_lr(), order=ident['epoch_order'][p['tails']-1], **obs))
            write(path/'epochs.json',p['epochs'])
            p['epoch_bce']=0.
            sch.step()
        if n==1 or n%T['log_interval']==0 or tail:
            rec = dict(seed=seed,cell=cell,step=n,visits=p['visits'],loss=loss,norm=norm,free=left,
                       train_seconds=p['train_seconds'],examples_per_second=p['visits']/p['train_seconds'])
            log(path/'events.jsonl',event='update',**rec)
            write(ROOT/'progress.json',dict(unix=time(),**rec))
        if n%T['checkpoint_interval']==0 or tail:
            clean.unchanged()
            save_checkpoint(path,ident,net,opt,sch,p,GPU)
    if stop:
        check(p['steps']==stop==50,'speed pilot')
        size = (path/read(path/'latest.json')['file']).stat().st_size
        free_end = free(ROOT, (2*T['n_models']+1)*size+(1<<30))
        speed = 40*T['batch']/p['timed']
        memory = peak(GPU)
        replay = restore_check(path,ident,net,opt,clean.batch(groups[50]))
        write(path/'pilot.json',dict(arm=cell,seed=seed,steps=stop,step51=replay,checkpoint_bytes=size,
              seconds=p['timed'],data_seconds=p['data_wait'],examples_per_second=speed,free=free_end,**memory))
        print('50-step pilot',cell,speed,'samples/s',flush=True)
        return
    check(p['visits']==T['visits'] and p['tails']==sch.last_epoch==len(p['epochs'])==T['epochs'], 'terminal')
    check(all(a.isfinite().all() for a in net.state_dict().values()),'nonfinite parameters')
    state = model_hash(net)
    probe = restore_probe(net,clean)
    check(model_hash(net)==state,'rollback probe mutated model')
    write(path/'trained.json',dict(**read(path/'latest.json'),verified=True,state_sha256=state,
          train_seconds=p['train_seconds'],tails=p['tails'],first_gradients=p['first_gradients'],
          examples_per_sec=p['visits']/p['train_seconds'],free_end=free(ROOT),
          epochs_sha=sha(path/'epochs.json'),restore=probe,**peak(GPU)))
    return terminal_check(path,ident,T,deep=True)


@torch.inference_mode()
def score_model(caches,identity,terminal):
    seed,cell = identity['seed'],identity['arm']
    path = folder(seed,cell)
    target = path/'scores.npz'
    if (path/'scored.json').exists():
        receipt = read(path/'scored.json')
        check(receipt['checkpoint']==terminal['sha256'] and sha(target)==receipt['scores'], 'resume scores')
        return receipt
    net = build(seed,cell).to(GPU).eval()
    load_checkpoint(path,identity,net,GPU,cfg=T)
    check(model_hash(net)==terminal['state_sha256'], 'final model SHA')
    start = perf_counter()
    result = {}
    for view in VIEWS:
        cache = caches[view]
        cache.unchanged()
        logits = torch.cat([net(cache.batch(group)[0]) for group in cache.predict.split(T['micro'])])
        check(logits.isfinite().all() and len(logits)==len(cache.predict),'scores')
        result[view] = logits.cpu().numpy()
        result[view+'_ids'] = np.asarray([cache.ids[j] for j in cache.predict.tolist()])
    check(model_hash(net)==terminal['state_sha256'], 'eval changed model')
    atomic(target,lambda f:np.savez(f,**result))
    with np.load(target,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in result.items()),'prediction round trip')
    receipt = dict(scores=sha(target),checkpoint=terminal['sha256'],seconds=perf_counter()-start,
                   n={v:len(result[v]) for v in VIEWS})
    write(path/'scored.json',receipt)
    return receipt


def run(ident,synthetic):
    data = read(DATA/'receipt.json')
    check(data['verified'] and all(data[k]==val for k,val in ident.items()),'unsealed release')
    caches = {v:Inputs(v,data) for v in VIEWS}
    clean = caches['clean']
    if not (ROOT/'preflight.json').exists():
        preflight(clean,synthetic['initial'])
    pilot = read(ROOT/'preflight.json')
    check(pilot['verified'] and pilot['initial']==synthetic['initial'],'fit pilot')
    base = dict(**ident,cache_receipt=sha(DATA/'receipt.json'),preflight=sha(ROOT/'preflight.json'),
                torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    pin(ROOT/'identity.json',base)
    init = {}

    def task(seed,cell,stop=None):
        groups,orders = plan(clean,seed,T)
        net = build(seed,cell)
        pair = dict(initial=model_hash(net),epoch_order=orders)
        check(pair==init.setdefault(seed,pair),'unpaired order/initialization')
        if seed==17:
            check(all(pilot[k]==v for k,v in pair.items()),'fit order')
        model = dict(**base,**pair,seed=seed,arm=cell,parameters=sum(p.numel() for p in net.parameters()))
        terminal = train(clean,groups,model,net,stop)
        del net
        if not stop:
            scored = score_model(caches,model,terminal)
            return dict(seed=seed,cell=cell,trained=sha(folder(seed,cell)/'trained.json'),**scored)

    if not (ROOT/'capacity.json').exists():
        for cell in ('S13','C13'):
            task(17,cell,50)
        speed = [read(folder(17,c)/'pilot.json') for c in ('S13','C13')]
        extra = max(r['checkpoint_bytes'] for r in speed)*(2*T['n_models']+1)+(1<<30)
        seconds = sum((6*T['visits']-50*T['batch'])/r['examples_per_second'] for r in speed)
        write(ROOT/'capacity.json',dict(pilots=speed,remaining_train_seconds=seconds,free=free(ROOT,extra),
                                       reserved_extra=extra,estimated_free=free(ROOT)-extra))
    endpoints=[]
    for seed in SEEDS:
        for cell in CELLS:
            endpoints.append(task(seed,cell))
            write(ROOT/'endpoints.json',endpoints)
            print('trained and scored',seed,cell,len(endpoints),flush=True)
    check(len(endpoints)==T['n_models']==12 and len({r['scores'] for r in endpoints})==12,'incomplete queue')
    write(ROOT/'complete.json',dict(**base,initialization=init,endpoints=endpoints,
          steps=T['steps']*len(endpoints),visits=T['visits']*len(endpoints),verified=True))
