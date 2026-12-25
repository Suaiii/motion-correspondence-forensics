"""Inspect already-trained input layers on the existing paired format panel.

Post hoc, CPU only. Never calls a classifier or scores another population.
"""
import numpy as np
import torch

from material import DATA, ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import TRAIN, HELD, REAL, SOURCES, SEEDS, subsets
from engine import model_hash
from event_model import build


CHANNELS = ('laplace', 'edge', 'chroma', 'diff', 'diff2', 'displacement', 'curvature')
START = (1,1,1,1,2,1,2)
FIELDS = ('raw_mad','write_mad','conv_mad','norm_mad','level_mad','changed',
          'active_before','active_after','mean_before','mean_after','high_before','high_after')
ARMS = ('OD', 'SD', 'TD')


def front(model, x, mapping):
    batch, time, channels, h, w = x.shape
    grid = model.grid(x, mapping)
    conv = model.channel_conv(grid.flatten(0,1))
    norm = model.channel_norm(conv).reshape(batch,time,channels,model.channel_width,h,w)
    spikes = model.input_dynamics(norm)
    check(torch.equal(spikes*4,torch.round(spikes*4)), 'not a five-level arm')
    return x, grid, conv.reshape_as(norm), norm, spikes


def differences(left, right):
    """Reduce each sample separately; exclude structural padding channel by channel."""
    metrics = []
    for ch, start in enumerate(START):
        x, y = [[a[:,start:,ch].flatten(1) for a in side] for side in (left,right)]
        mad = [(p-q).abs().mean(1) for p,q in zip(x,y)]
        boolean = [(x[4]!=y[4]), (x[4]>0), (y[4]>0)]
        extra = [z.float().mean(1) for z in boolean] + [x[4].mean(1),y[4].mean(1)]
        extra += [(q[1]>=.99).float().mean(1) for q in (x,y)]
        metrics.append(torch.stack([*mad,*extra], dim=1))
    return torch.stack(metrics,dim=1).numpy().astype(float)


def inspect(model, x, y, history):
    a, b = front(model, x, model.mapping), front(model, y, model.mapping)
    out = {'crf_vs_clean':differences(a,b)}
    if history:
        for title, data, base in (('clean',x,a),('crf',y,b)):
            ref = front(model, data, 'S')
            for p,q in zip(base,ref):
                check(torch.equal(p[:,:,5:],q[:,:,5:]) and torch.equal(p[:,:2],q[:,:2]),
                      'history affecting trajectories or padding')
            out['T_vs_S_'+title] = differences(ref,base)
    return out


def weights(seed, arm):
    d = TRAIN / f'seed{seed}' / arm
    meta = read(d/'trained.json')
    p = d/meta['file']
    check(meta['verified'] and meta['steps']==1880 and meta['sha256']==sha(p), 'checkpoint')
    net = build(seed,arm)
    state = torch.load(p, weights_only=True, map_location='cpu')
    check(state['identity']==meta['identity'] and state['identity']['arm']==arm and
          state['identity']['seed']==seed and state['progress']['steps']==1880, 'identity')
    net.load_state_dict(state['model'],strict=True)
    check(model_hash(net)==meta['state_sha256'],'model weights')
    return net.eval().requires_grad_(False),meta['sha256']


def materials():
    rows, data = load_material()
    sets = subsets(rows)
    prior = read(ROOT/'control/paired/receipt.json')
    check(prior['checked'] and prior['n_models']==24,'incomplete models')
    ids = sorted(set(sets['scale320']) & set(sets['crf32']))
    labels = np.array([name(rows[i]) for i in ids])
    check(sets['scale320']==sets['scale480'] and len(ids)==1207 and sum(labels==REAL)==512
          and np.isin(labels,HELD).sum()==568,'format panel')
    cache = DATA/'crf32.pt'
    check(sha(cache)==prior['views']['crf32'] and
          read(DATA/'clean.ready.json')['sha256']==prior['views']['clean'],'cache hashes')
    other = torch.load(cache, map_location='cpu', mmap=True, weights_only=True)
    lookup = {x['sample_id']:j for j,x in enumerate(other['rows'])}
    for i in ids:
        y = other['rows'][lookup[i]]
        check(all(rows[i][k]==y[k] for k in ('native_pts','label','expected_sha256','ancestor_id')),
              'mismatched panel')
    x = data['residual'][[rows[i]['index'] for i in ids]]
    y = other['residual'][[lookup[i] for i in ids]]
    return x, y, labels


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    version = snapshot()
    x, y, labels = materials()
    cells, states = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            free(ROOT)
            key = f'{seed}/{arm}'
            model, states[key] = weights(seed,arm)
            batches = [inspect(model,p,q,arm=='TD') for p,q in zip(x.split(8),y.split(8))]
            for test in batches[0]:
                data = np.concatenate([item[test] for item in batches])
                check(data.shape==(len(labels),len(CHANNELS),len(FIELDS)) and
                      np.isfinite(data).all(),'layer statistics')
                cells[key+'/'+test] = {g:data[labels==g].mean(0).tolist() for g in SOURCES}
            print(key, len(batches), 'batches', flush=True)
    summary = {}
    for variant in sorted(set(k.split('/',1)[1] for k in cells)):
        summary[variant] = {}
        for label, groups in [('real',[REAL]), ('pika',['pika']), ('held',HELD)]:
            values = np.array([cells[f'{s}/{variant}'][g] for s in SEEDS for g in groups]).mean(0)
            if 'T_vs_S_' in variant:
                check((values[5:, :6]==0).all() and (values[:5,5]>0).all(),'structural contrast')
            parts = dict(zip(CHANNELS,values))
            parts.update(pixel=values[:5].mean(0),trajectory=values[5:].mean(0))
            summary[variant][label] = {k:dict(zip(FIELDS,q.tolist())) for k,q in parts.items()}
        print(variant,[(name_,round(t['pixel']['changed']*100,3)) for name_,t in summary[variant].items()])
    dest = ROOT/'control/input_path'
    dest.mkdir(exist_ok=True)
    pin(dest/'cells.json',cells)
    pin(dest/'summary.json',summary)
    pin(dest/'receipt.json',dict(verified=True,commit=version['commit'],seeds=SEEDS,arms=ARMS,
        parent=sha(ROOT/'control/paired/receipt.json'),weights=states,counts={g:int(sum(labels==g)) for g in SOURCES},
        cells=sha(dest/'cells.json'),summary=sha(dest/'summary.json'),channels=CHANNELS,fields=FIELDS,
        first_valid=START,rule='CPU FP32, no classifier. Within-clip, then source, seed and channel means. '
        'Compare CRF32 vs raw in same network or TD vs S encoding in frozen TD. No transfer claim.'))


if __name__ == '__main__':
    main()
