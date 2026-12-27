"""Verify immutable fits, material bindings, update order and replay predictions; no optimization."""
import hashlib
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
import torch

from bottleneck_refit import digest, features, require
from bottleneck_audit import REAL, VIEWS
from coverage_train import save_json
from input_train import GridSTHead, load


def read(p):
    return json.loads(p.read_bytes())


def verify_model(model, matrices, fit_x, motion, scores, key, ids):
    mu, sd, beta = (model[k] for k in ['mu', 'sd', 'beta'])
    n = len(motion)
    low = motion <= np.percentile(motion, 10)
    ratio = np.sqrt((n-low.sum())/low.sum())
    weights = np.where(low, ratio, 1.)
    w = np.r_[.5*weights/weights.sum(), np.full(n, .5/n)]
    require(np.array_equal(model['train'], ids) and np.allclose(w, model['sample_weight'], atol=1e-14, rtol=0),
            key+' IDs and weights')
    require(np.allclose(mu, fit_x.mean(0), rtol=0, atol=1e-10) and
            np.allclose(sd, np.maximum(fit_x.std(0), 1e-6), rtol=0, atol=1e-10), 'normalization')
    norm = (fit_x-mu)/sd
    logits = norm@beta[:-1]+beta[-1]
    residual = (np.exp(-np.logaddexp(0., -logits))-np.repeat([0., 1.], n))*w
    g = np.r_[norm.T@residual + beta[:-1]*.001, residual.sum()]
    err = float(abs(g).max())
    require(err < 1.01e-9, key+' gradient')
    delta = []
    for view, x in zip(VIEWS, matrices, strict=True):
        # Apply a single affine map instead of standardizing each row at scoring time.
        replay = x@(beta[:-1]/sd)+(beta[-1]-mu@(beta[:-1]/sd))
        delta.append(float(abs(replay-scores[key+'_'+view]).max()))
    require(max(delta)<1e-8, key+' linear predictions')
    return dict(max_gradient=err, delta=delta, low=int(low.sum()), n_per_class=n)


def training_a(root, a, meta, packets):
    roster = read(a/'roster.json')
    require(all(digest(a/f)==s for f,s in read(a/'base.json').items()), 'base seal')
    cfg = read(a/'mix1/config.json')
    dense = torch.load(root/cfg['parent_cache']/'dense.pt', mmap=True, map_location='cpu', weights_only=True)
    extra = {(r['ancestor_id'],r['generator']):i for i,r in enumerate(dense['rows'])
             if r['split']=='train' and r['label']==1}
    units = read(a/'admit1/eligible.json')
    require(len(set(units))==389 and len(extra)==798, 'admission')
    if packets['D_M_17'][0].parent.name=='mix2':
        path = a/'gpu_native2'
        require(digest(path/'receipt.json')==read(a/'mix2/receipt.json')['native'] and
                digest(path/'native.npz')==read(path/'receipt.json')['native'], 'native mix seal')
        with np.load(path/'native.npz') as data:
            ids = data['ids'].tolist()
            image = data['residual']
            require(len(set(ids))==len(image)==778, 'native rows')
            by_id = dict(zip(ids,image,strict=True))
    else:
        by_id = None
    keys = [i for i,q in meta.items() if q['split']=='train']
    reals = [i for i in keys if meta[i]['real_source']==REAL and not meta[i]['label']]
    fake = [i for i in keys if meta[i]['generator']=='pika' and meta[i]['label']]
    require(len(reals)==len(fake)==6000 and set(reals)==set(roster['real'])
            and set(fake)==set(roster['pika']), 'A training pool')
    idx = {i:j for j,i in enumerate(roster['clean'])}
    out = {}
    for arm in ['D','F']:
        matrices = [np.load(a/f'{arm}_{v}.npy', mmap_mode='r') for v in VIEWS]
        for seed in (17,29,43):
            def order(group, seq):
                return sorted(seq, key=lambda i:hashlib.sha256(f'coverage1:{seed}:{group}:{i}'.encode()).hexdigest())
            u = order('unit',units)[:388]
            rows = [extra[k, 'HunyuanVideo' if j<194 else 'Wan2.1'] for j,k in enumerate(u)]
            add = [dense['rows'][j]['sample_id'] for j in rows]
            require(not set(add) & set(meta) and len(set(add))==388, 'additional IDs')
            raw = dense['residual'][rows].numpy() if by_id is None else np.stack([by_id[i] for i in add])
            xtra = features(raw, arm)
            real, pika = order('real', reals), order('pika', fake)
            for tag, n, num in [('P6',6000,6000),('P',582,582),('M',582,194),('L',6000,5612)]:
                if tag=='P6' and seed!=17:
                    continue
                key = f'{arm}_{tag}'+('' if tag=='P6' else f'_{seed}')
                ids = real[:n]+pika[:num]
                x = matrices[0][[idx[i] for i in ids]]
                if n!=num:
                    ids += add
                    x = np.vstack((x,xtra))
                path, scores = packets[key]
                motion = np.array([roster['real'][i] for i in real[:n]])
                out[key] = verify_model(np.load(path),matrices,x,motion,scores,key,ids)
                print(key, 'replayed', flush=True)
    return out


def verify(root, manifest, line):
    torch.set_num_threads(2)
    ctrl = root/'snn_bottleneck_20261227_v1/control'
    folder = 'coverage1' if line=='A' else 'input2'
    meta = {r['sample_id']:r for r in map(json.loads,(root/'snn_event_20261225_v1/data/cohort.jsonl').open())}
    packet, roster = {}, read(ctrl/'coverage1/roster.json')
    for k, entry in read(manifest).items():
        if not k.startswith(folder+'/'):
            continue
        path = ctrl/k
        require(digest(path/'receipt.json')==entry['sha'], 'receipt digest')
        info = read(path/'receipt.json')
        if 'scores' not in info:
            continue
        require(info['verified'] and digest(path/'scores.npz')==info['scores'], 'score digest')
        scores = np.load(path/'scores.npz', allow_pickle=False)
        require(np.array_equal(scores['ids'],roster['clean']) and
                np.array_equal(scores['cids'],roster['crf32']), 'identical score IDs')
        for key, run in info['runs'].items():
            file = path/(key+('.pt' if '_R1_' in key else '.npz'))
            require(key not in packet and digest(file)==run['model'], key+' model hash')
            packet[key] = (file, scores)
    if line=='A':
        out = training_a(root,ctrl/folder,meta,packet)
    else:
        with (root/'r016_training_20261201/gpu.lock').open('a+b') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            out = training_b(root,ctrl/folder,meta,packet)
    require(packet.keys()==out.keys() and len(out)==(20 if line=='A' else 22), 'all fits')
    save_json(Path('replay.json'),dict(manifest=digest(manifest),script=digest(Path(__file__)),models=out))
    print('verified',digest(Path('replay.json')),flush=True)


def event_map(raw, arm):
    # Build a separate tensor at each time, with previous rounding error carried at half scale.
    result = torch.empty_like(raw, device='cuda')
    for j in range(0,len(raw),512):
        x = raw[j:j+512].cuda().double()
        remainder = 0.
        for t in range(8):
            u = x[:,t]/(x[:,t]+1.)
            if arm=='D':
                value = 16*u+remainder
                counts = (value+.5).floor().clip(0,16)
                remainder = .5*(value-counts)
                u = counts/16
            result[j:j+512,t] = u
    return result


def training_b(root, b, meta, packets):
    cfg = read(b/'linear/config.json')
    keys = [i for i,q in meta.items() if q['split']=='train']
    keys.sort(key=lambda i:(meta[i]['label'], hashlib.sha256(('b:snn-b-train:'+i).encode()).hexdigest()))
    motion = read(b.parent/'coverage1/roster.json')['real']
    train_motion = np.array([motion[i] for i in keys[:6000]])
    out = {}
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    for variant in ['E0','E1','S']:
        panels, train, y, w = load(root,cfg,variant)
        require(np.array_equal(panels['clean'][0][train],keys) and np.array_equal(y,np.repeat([0,1],6000)),
                'B training rows')
        for arm in ['D','F']:
            for seed in [17,29,43]:
                key = f'{variant}_R1_{arm}_{seed}'
                path, scores = packets[key]
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                rng = np.random.default_rng(seed)
                stream = np.concatenate([rng.permutation(train) for _ in range(11)])[:120320]
                require(np.array_equal(checkpoint['order'],stream) and checkpoint['seed']==seed
                        and checkpoint['arm']==arm, key+' sequence')
                torch.manual_seed(seed)
                model = GridSTHead()
                init = hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.parameters())).hexdigest()
                require(checkpoint['init']==init, key+' initialization')
                net = read(path.with_suffix('.json'))
                require(net['order']==hashlib.sha256(stream.tobytes()).hexdigest()
                        and net['steps']==net['trace'][-1][0]==1880 and net['init']==init, key+' endpoint')
                out[key] = dict(init=init, order=net['order'], delta=[])
            matrices = []
            for v in VIEWS:
                ids, raw = panels[v]
                maps = event_map(raw,arm)
                for seed in [17,29,43]:
                    key = f'{variant}_R1_{arm}_{seed}'
                    path, scores = packets[key]
                    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
                    model.cuda().eval()
                    with torch.inference_mode():
                        z = torch.cat([model(batch) for batch in maps.split(128)]).cpu().numpy()
                    delta = float(abs(z-scores[key+'_'+v]).max())
                    require(delta<1e-6, key+' neural predictions')
                    out[key]['delta'].append(delta)
                del maps
                if variant!='E0':
                    matrices.append(np.concatenate([features(x.numpy(),arm) for x in raw.split(96)]))
            if variant!='E0':
                key = f'{variant}_R0_{arm}'
                path,scores = packets[key]
                out[key] = verify_model(np.load(path),matrices,matrices[0][train],train_motion,scores,key,keys)
            print(variant, arm, 'replayed', flush=True)
    return out


if __name__ == '__main__':
    require(sys.argv[3] in ('A','B'), 'study')
    verify(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
