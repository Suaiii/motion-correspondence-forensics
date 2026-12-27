"""Locked paired B: neural temporal readout and fixed relation readout from a shared event tensor."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bottleneck_refit import digest, require, features, fit, SEALS
from coverage_train import save_json


# B session a065ee2. Each output cell has exactly 2x2x2 nonoverlapping samples.
class GridSTHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(7, 24, 3, padding=1)
        self.norm = nn.GroupNorm(6, 24)
        self.depth = nn.Conv3d(24, 24, 3, padding=1, groups=24)
        self.head = nn.Sequential(nn.Linear(24 * 4 * 7 * 7, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4)
        x = F.gelu(self.norm(self.conv(x)))
        x = F.gelu(self.depth(x))
        x = F.avg_pool3d(x, 2, 2).flatten(1)
        return self.head(x).squeeze(1)


def order_stream(train, seed, steps, batch):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < steps * batch:
        out.extend(rng.permutation(train).tolist())
    out = np.asarray(out[:steps * batch], dtype=np.int64)
    return out


def encode(x,arm):
    z = torch.empty_like(x)
    for i in range(0,len(x),384):
        u = x[i:i+384].double()
        u = u/(1+u)
        if arm=='D':
            e = 0.
            for t in range(8):
                pre = u[:,t]*16 + .5*e
                n = torch.floor(pre+.5).clamp(0,16)
                e = pre-n
                u[:,t] = n/16
        z[i:i+384] = u.float()
    return z


def load(root,cfg,variant):
    data = root/cfg['input_run']
    manifest = data/'cohort.jsonl'
    require(digest(manifest)==cfg['cohort_sha256'], 'manifest')
    by_id = {r['sample_id']:r for r in map(json.loads,manifest.open())}
    panels = {}
    for view in cfg['views']:
        src = data/(view+'.pt')
        require(digest(src)==cfg[view+'_sha256']==SEALS['data/'+src.name], 'view seal')
        pack = torch.load(src,map_location='cpu',weights_only=True,mmap=True)
        rows = pack['rows']
        ids = [r['sample_id'] for r in rows]
        require(len(ids)==len(set(ids))==len(pack['residual']) and
                all(all(by_id[i][k]==r[k] for k in ('label','split','ancestor_id','expected_sha256','native_pts','generator','real_source'))
                    for i,r in zip(ids,rows,strict=True)), 'cache row binding')
        if view == 'clean':
            def order(i):
                return hashlib.sha256(('b:snn-b-train:'+ids[i]).encode()).digest()
            train = [i for label in (0,1) for i in sorted([j for j,r in enumerate(rows) if
                     r['split']=='train' and r['label']==label],key=order)]
            require(len(train)==12000 and all((rows[j]['real_source'] or rows[j]['generator'])==
                    ('kinetics400' if i<6000 else 'pika') for i,j in enumerate(train)), 'order and labels')
            labels = np.array([rows[i]['label'] for i in train])
            motion = np.array([rows[i]['mean_motion'] for i in train[:6000]])
            low = motion <= np.quantile(motion,.1)
            require(low.sum()==600 and labels.sum()==6000 and len(set(train))==12000,'training panel')
            weights = np.r_[np.where(low,2.5,5./6),np.ones(6000)]
            require(set(ids)==set(by_id) and len(ids)==23557,'clean set')
        else:
            require(len(ids)==10544 and all(r['split']=='development_test' for r in rows), 'crf roster')
        x = pack['residual']
        if variant!='E0':
            from input_motion import replace
            x = replace(x,ids,root/cfg['run']/'motion2',view,variant,cfg)
        panels[view] = (np.array(ids),x)
    return panels, np.array(train), labels, weights


def logits(model,x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(v) for v in x.split(128)]).detach().cpu().double().numpy()


def neural(cfg,panels,train,y,w,variant):
    p = cfg['r1']
    require(torch.cuda.device_count()==1, 'single GPU')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    target = torch.tensor(y,dtype=torch.float32,device='cuda')
    weight = torch.tensor(w,dtype=torch.float32,device='cuda')
    row = torch.tensor(train,dtype=torch.long,device='cuda')
    runs = {}
    for arm in ['D','F']:
        maps = {v:encode(raw.to('cuda'),arm) for v,(_,raw) in panels.items()}
        x = maps['clean'][row]
        for seed in cfg['seeds']:
            tag = f'{variant}_R1_{arm}_{seed}'
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = GridSTHead().cuda()
            opt = torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=p['steps'],eta_min=p['min_lr'])
            stream = order_stream(np.arange(len(train)),seed,p['steps'],p['batch_size'])
            require(len(stream)==p['visits'] and np.unique(stream).size==len(train),'full order')
            index = torch.tensor(stream,device='cuda').view(p['steps'],p['batch_size'])
            init = hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.parameters())).hexdigest()
            trace = []
            for i,ix in enumerate(index,1):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[ix]),target[ix],weight=weight[ix])
                loss.backward()
                g = nn.utils.clip_grad_norm_(model.parameters(),p['gradient_clip'],error_if_nonfinite=True)
                opt.step()
                sch.step()
                if i==1 or i%188==0:
                    trace.append([i,loss.item(),g.item()])
                    print(tag,trace[-1],flush=True)
            net = Path(tag+'.pt')
            torch.save(dict(state=model.state_dict(),seed=seed,arm=arm,order=train[stream].tolist(),init=init),net)
            for v,values in maps.items():
                sc = logits(model,values)
                require(np.isfinite(sc).all(),'finite score')
                yield tag+'_'+v,sc
            runs[tag]=dict(steps=i,trace=trace,model=digest(net),init=init,
                           order=hashlib.sha256(train[stream].tobytes()).hexdigest())
            save_json(Path(tag+'.json'),runs[tag])
            print('complete',tag,flush=True)
        del x,maps
    yield 'runs',runs


def main(root,config,variant):
    start = time.monotonic()
    torch.set_num_threads(2)
    cfg = json.loads(config.read_bytes())
    require(variant in cfg['arms'] and not Path('scores.npz').exists(),'variant')
    with (root/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        panels,train,y,w = load(root,cfg,variant)
        print(variant,'training',len(train),flush=True)
        data = dict(neural(cfg,panels,train,y,w,variant))
        runs = data.pop('runs')
        np.savez('scores.npz',ids=panels['clean'][0],cids=panels['crf32'][0],**data)
        report = dict(verified=True,runs=runs,variant=variant,script=digest(Path(__file__)),config=digest(config),
                      scores=digest(Path('scores.npz')),seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
        save_json(Path('receipt.json'),report)
        print('verified',digest(Path('receipt.json')),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
