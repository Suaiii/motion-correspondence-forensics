"""Paired, resumable optimization and frozen inference. No validation-driven choices."""
from hashlib import sha256
from time import perf_counter
import time
import torch
from torch.nn import functional as F

from common import CFG, atomic, check, free, log, read, receipt, sha, write
from cache import id_hash, publish
from event_model import build


def configure():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def model_hash(net):
    h = sha256()
    for name,x in sorted(net.state_dict().items()):
        a = x.detach().cpu().contiguous().numpy()
        h.update(repr((name,str(a.dtype),a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def plan(clean, seed, cfg=CFG):
    train = clean.train
    n, pilot, batch = len(train), cfg['pilot'], cfg['batch']
    check(n==cfg['train_n'] and pilot==2*batch and n%batch==cfg['tail'] and batch%cfg['micro']==0,
          'batch schedule')
    check(n*cfg['epochs']==cfg['visits'] and cfg['steps_per_epoch']==(n+batch-1)//batch and
          cfg['steps']==cfg['epochs']*cfg['steps_per_epoch'], 'visits')
    generator = torch.Generator().manual_seed(seed)
    groups, epochs = [], []
    for e in range(cfg['epochs']):
        order = train[torch.randperm(n,generator=generator)]
        if e==0:
            y = clean.y[order]
            keep = torch.zeros_like(y,dtype=torch.bool)
            for label in (0,1):
                keep[(y==label).nonzero().flatten()[:pilot//2]] = True
            order = torch.cat((order[keep],order[~keep]))
            check(keep.sum().item()==pilot and clean.y[order[:pilot]].sum().item()==pilot//2, 'pilot')
        check(torch.equal(order.sort().values,train.sort().values),'epoch coverage')
        epochs.append(id_hash(clean.rows[i]['sample_id'] for i in order.tolist()))
        groups.extend(order.split(batch))
    check(len(groups)==cfg['steps'] and sum(map(len,groups))==cfg['visits'], 'update count')
    return groups, epochs


def make_identity(snapshot, seed, cell, clean, net, order):
    return dict(**snapshot, seed=seed, arm=cell, clean_sha256=clean.seal['sha256'],
                clean_commit=clean.seal['commit'], initial=model_hash(net), epoch_order=order,
                parameters=sum(p.numel() for p in net.parameters()),torch=str(torch.__version__),
                cuda=torch.version.cuda)


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def peak(device):
    if device.type=='cuda':
        return dict(peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))
    return dict(peak_allocated=0,peak_reserved=0)


def parts(x):
    # Keep t=0 separate. Reductions never mix time with batch or spatial axes.
    a = x.transpose(0,1).reshape(x.shape[1],-1)
    return [a.mean(1),a.square().mean(1),a.amin(1),a.amax(1),
            (a<=.01).float().mean(1),(a>=.99).float().mean(1)]


def observations(obs):
    out = {}
    for key,x in obs.items():
        out[key] = dict(zip(('mean','mean_sq','min','max','le_001','ge_099'),parts(x)))
        if key=='levels':
            levels = (x.transpose(0,1).reshape(x.shape[1],-1)*4+.5).floor()
            for i in range(5):
                out[key][f'bin_{i}'] = (levels==i).float().mean(1)
            out[key]['off_grid'] = ((x*4).round()!=x*4).float().transpose(0,1).reshape(x.shape[1],-1).mean(1)
    return out


def summary(obs):
    return {k:{name:value.cpu().tolist() for name,value in group.items()} for k,group in obs.items()}


@torch.inference_mode()
def probe(net, clean, rows, device, cfg=CFG):
    """Hold weights fixed. S and T see identical clips through the same discrete input."""
    net.eval()
    check(net.input_discrete and net.block_discrete, 'pilot needs discrete input and blocks')
    before = model_hash(net)
    t0 = perf_counter()
    totals = {}
    example = None
    for ix in rows.split(cfg['micro']):
        x = clean.x[ix].to(device)
        _, left = net(x,True,mapping='S')
        _, right = net(x,True,mapping='T')
        for name in left:
            size = (8,-1)
            a,b = left[name].transpose(0,1).reshape(size),right[name].transpose(0,1).reshape(size)
            values = torch.stack(((a-b).abs().mean(1),(a!=b).float().mean(1),a.mean(1),b.mean(1)))
            totals[name] = totals.get(name,0.) + values*len(ix)
        if example is None:
            example = dict(S=summary(observations(left)),T=summary(observations(right)))
    sync(device)
    result = {k:dict(zip(('mad','changed_fraction','S_mean','T_mean'),(v/len(rows)).cpu().tolist()))
              for k,v in totals.items()}
    for name in ('write','conv','norm','levels'):
        f = result[name]['changed_fraction']
        check(f[0]==0 and f[1]==0 and sum(f[2:])>0, 'S/T history, normalization or quantization '+name)
    check(model_hash(net)==before, 'pilot changed model')
    return dict(n=len(rows),seconds=perf_counter()-t0, paired=result,first_micro=example,
                sample_id_sha256=id_hash(clean.rows[i]['sample_id'] for i in rows.tolist()))


def optimizer_for(net, cfg=CFG):
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['lr'],
                            weight_decay=cfg['weight_decay'],betas=tuple(cfg['betas']),eps=cfg['eps'],foreach=True)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])


def update(net, opt, clean, group, device, cfg=CFG):
    opt.zero_grad(set_to_none=True)
    x = clean.x[group].to(device)
    y = clean.y[group].to(device)
    loss = torch.zeros((),device=device)
    for xx,yy in zip(x.split(cfg['micro']),y.split(cfg['micro'])):
        score = net(xx)
        value = F.binary_cross_entropy_with_logits(score,yy,reduction='sum') / len(group)
        value.backward()
        loss += value.detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip'],error_if_nonfinite=True)
    opt.step()
    return loss,norm


def gradient_check(net):
    check(all(p.grad is None for p in net.classifier.parameters()),'semantic head active')
    selected = ['event_scale','log_tau','log_threshold','channel_conv.weight','blocks.0.qkv.weight',
                f'blocks.{len(net.blocks)-1}.fc2.weight','gate.weight','auxiliary_head.weight']
    if net.dense_reference:
        check(net.log_tau.grad is None and net.log_threshold.grad is None, 'dense arm used a spike parameter')
        selected[1:3] = ['local_mix.weight', 'fusion.0.weight']
    params = dict(net.named_parameters())
    norms = {k:float(params[k].grad.norm()) for k in selected}
    check(all(0<v<float('inf') for v in norms.values()), ('missing train path',norms))
    return norms


def cursor(cfg, step):
    epochs, part = divmod(step,cfg['steps_per_epoch'])
    return epochs*cfg['train_n']+part*cfg['batch']


def save_checkpoint(folder, identity, net, opt, scheduler, progress, device):
    # The previous generation remains valid until latest.json is durable.
    free(folder,128 << 20)
    pointer = folder/'latest.json'
    slot = 1-read(pointer)['slot'] if pointer.exists() else 0
    target = folder/f'checkpoint-{slot}.pt'
    state = dict(identity=identity,progress=progress,model=net.state_dict(),optimizer=opt.state_dict(),
                 scheduler=scheduler.state_dict(),cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
    atomic(target,lambda f:torch.save(state,f))
    return receipt(pointer,identity,target,slot=slot,steps=progress['steps'],visits=progress['visits'])


def load_checkpoint(folder, identity, net, device, opt=None, scheduler=None, cfg=CFG):
    pointer = read(folder/'latest.json')
    check(pointer['identity']==identity and pointer['slot'] in (0,1) and
          pointer['file']==f"checkpoint-{pointer['slot']}.pt", 'checkpoint identity or slot')
    src = folder/pointer['file']
    check(sha(src)==pointer['sha256'],'checkpoint digest')
    state = torch.load(src,weights_only=True,map_location='cpu')
    p = state['progress']
    check(state['identity']==identity and 0<p['steps']<=cfg['steps'] and p['steps']==pointer['steps'] and
          p['visits']==pointer['visits']==cursor(cfg,p['steps']) and
          state['scheduler']['last_epoch']==p['steps']//cfg['steps_per_epoch'], 'checkpoint cursor')
    net.load_state_dict(state['model'],strict=True)
    if opt is not None:
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['cpu_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state(state['gpu_rng'],device)
    return p


def terminal_check(folder, identity, cfg=CFG, deep=False):
    final = read(folder/'trained.json')
    ptr = read(folder/'latest.json')
    check(all(final[k]==v for k,v in ptr.items()) and ptr['identity']==identity and
          final['verified'] is True and ptr['steps']==cfg['steps'] and ptr['visits']==cfg['visits'] and
          final['tails']==cfg['epochs'] and final['state_sha256']!=identity['initial'] and
          final['first_gradients'] and final['examples_per_sec']>0, 'incomplete training')
    if deep:
        check(sha(folder/ptr['file'])==ptr['sha256'],'terminal SHA')
    return final


def train(folder, clean, groups, net, identity, device, cfg=CFG, *, stop_after=None, setup=None):
    """No caller in production sets stop_after. Tests interrupt the actual training loop."""
    start = perf_counter()
    net.to(device)
    opt,scheduler = optimizer_for(net,cfg)
    if (folder/'trained.json').exists():
        return terminal_check(folder,identity,cfg,deep=True)
    first = torch.cat(groups[:2])
    if (folder/'latest.json').is_file():
        p = load_checkpoint(folder,identity,net,device,opt,scheduler,cfg)
        log(folder/'events.jsonl',event='resume',step=p['steps'],visits=p['visits'])
    else:
        p = dict(steps=0,visits=0,tails=0,train_seconds=0.,free_start=free(folder),
                 first_gradients={},setup=setup or {},initialization_s=perf_counter()-start)
        if (identity['seed'],identity['arm'])==(17,'OD'):
            paired = probe(net,clean,first,device,cfg)
            write(folder/'paired_probe.json',paired)
        net.eval()
        with torch.inference_mode():
            _,sample = net(clean.x[first[:cfg['micro']]].to(device),True)
            write(folder/'initial_diagnostics.json',summary(observations(sample)))
            del sample
    net.train()
    begin = p['steps']
    sync(device)
    for j in range(begin,len(groups)):
        n = j+1
        group = groups[j]
        free(folder)
        lr = opt.param_groups[0]['lr']
        before = perf_counter()
        loss,norm = update(net,opt,clean,group,device,cfg)
        if n==1:
            p['first_gradients']=gradient_check(net)
        end_epoch = n%cfg['steps_per_epoch']==0
        if end_epoch:
            scheduler.step()
        sync(device)
        p['train_seconds'] += perf_counter()-before
        check(torch.isfinite(loss).item() and len(group)==(cfg['tail'] if end_epoch else cfg['batch']), 'loss or tail')
        p.update(steps=n,visits=p['visits']+len(group),tails=p['tails']+int(end_epoch))
        check(p['visits']==cursor(cfg,n),'training index')
        speed = p['visits']/p['train_seconds']
        if n<=2 or n%cfg['log_interval']==0 or end_epoch:
            rec = dict(step=n,visits=p['visits'],epoch=j//cfg['steps_per_epoch']+1,group=len(group),
                       train_s=p['train_seconds'],examples_per_sec=speed,loss=float(loss),grad_norm=float(norm),
                       lr=lr,eta_train_s=(cfg['visits']-p['visits'])/speed,free_bytes=free(folder),**peak(device))
            log(folder/'events.jsonl',event='train',**rec)
            write(folder/'progress.json',dict(**rec,unix=time.time()))
        if n==2 or n%cfg['checkpoint_interval']==0 or end_epoch or n==stop_after:
            clean.unchanged()
            if n==2:
                # Both updates are retained. Timings are a pilot extrapolation, not measured total time.
                projected=24*cfg['visits']/speed
                write(folder/'pilot.json',dict(**rec,estimated_24_train_s=projected,
                      free_before=p['free_start'],free_delta=p['free_start']-free(folder),
                      elapsed_before_save_s=perf_counter()-start,first_gradients=p['first_gradients'],setup=p['setup']))
            saved = save_checkpoint(folder,identity,net,opt,scheduler,p,device)
            if n==2:
                pilot = read(folder/'pilot.json')
                count = (folder/saved['file']).stat().st_size
                pilot.update(measured_checkpoint_bytes=count, projected_24_two_slot_bytes=2*24*count,
                             free_after_save=free(folder),elapsed_with_save_s=perf_counter()-start,
                             projected_24_train_visits=24*cfg['visits'])
                write(folder/'pilot.json',pilot)
                if (identity['seed'],identity['arm'])==(17,'OD'):
                    free(folder, (2*24-1)*count)
            if n==stop_after:
                return None
    check(p['visits']==cfg['visits'] and p['tails']==cfg['epochs'] and scheduler.last_epoch==cfg['epochs'], 'terminal step')
    clean.unchanged()
    net.eval()
    with torch.inference_mode():
        _,sample = net(clean.x[first[:cfg['micro']]].to(device),True)
        write(folder/'terminal_diagnostics.json',summary(observations(sample)))
    check(all(torch.isfinite(x).all().item() for x in net.state_dict().values()),'terminal parameters')
    terminal = dict(**read(folder/'latest.json'),verified=True,state_sha256=model_hash(net),
                    train_seconds=p['train_seconds'],tails=p['tails'],first_gradients=p['first_gradients'],
                    examples_per_sec=p['visits']/p['train_seconds'],last_session_s=perf_counter()-start,
                    setup=p['setup'],free_end=free(folder),**peak(device))
    check(terminal['state_sha256']!=identity['initial'],'no learning')
    write(folder/'trained.json',terminal)
    return terminal_check(folder,identity,cfg,deep=True)


@torch.inference_mode()
def predict(folder, cache, net, identity, device, cfg=CFG, *, setup=None):
    terminal = terminal_check(folder,identity,cfg)
    load_checkpoint(folder,identity,net,device,cfg=cfg)
    check(model_hash(net)==terminal['state_sha256'],'terminal model mismatch')
    net.to(device).eval().requires_grad_(False)
    sync(device)
    t0 = perf_counter()
    outputs = []
    for i,ix in enumerate(cache.predict.split(cfg['micro'])):
        if i%64==0:
            free(folder)
        outputs.append(net(cache.x[ix].to(device)))
    logits = torch.cat(outputs).cpu().numpy()
    duration = perf_counter()-t0
    check(model_hash(net)==terminal['state_sha256'] and not any(m.training for m in net.modules()), 'inference mutated model')
    info = dict(seconds=duration,examples_per_sec=len(logits)/duration,setup=setup or {},**peak(device))
    return publish(folder,cache,logits,identity,terminal,info)
