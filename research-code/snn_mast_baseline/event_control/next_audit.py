"""Secondary check independent of the P1 writer and the project metrics. No model selection."""
from collections import defaultdict
import json
from pathlib import Path
import hashlib
import numpy as np

BASE = Path('/root/autodl-tmp/cvpr27/runs')
DATA = BASE/'snn_event_20261225_v1/data'
P = BASE/'snn_event_next_20261226_v1/p1'
OLD = BASE/'snn_event_match_20261226_v1'
REAL = 'kinetics400'
FAKE = ('ModelScope','MorphStudio','MoonValley','HotShot','Show_1','Gen2','Crafter','Lavie','Sora')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(condition, name):
    if not condition:
        raise ValueError(name)


def units(x):
    v = x.astype(np.float64)
    raw = v/(1+v)*16
    s = np.empty_like(v, dtype=np.int16)
    err = 0
    for t in range(8):
        val = raw[:,t] + .5*err
        s[:,t] = np.clip(np.floor(val+.5), 0, 16)
        err = val - s[:,t]
    return np.stack([s[:,2:,:,i::2,j::2] for i,j in [(0,0),(0,1),(1,0),(1,1)]],-1)


def assignment(q, shift):
    # Common denominator of the two centered group means is 40 in integer counts.
    ps, xs = [g.sum(axis=2, keepdims=True, dtype=np.int16) for g in (q[:,:,:5], q[:,:,5:])]
    p = 2*(4*ps - ps.sum(-1,keepdims=True))
    x = 5*(4*xs - xs.sum(-1,keepdims=True))
    patterns = []
    for a,b,r in [(p,x,5),(x,p,2)]:
        patterns.append(np.repeat(np.abs(a-np.roll(b,(shift,shift),(-3,-2))),r,axis=2))
    gap = np.concatenate(patterns,axis=2)
    donor, dest = gap.argmin(-1), gap.argmax(-1)
    d = np.take_along_axis(q,donor[...,None],-1)[...,0]
    r = np.take_along_axis(q,dest[...,None],-1)[...,0]
    active = (np.ptp(gap,axis=-1)>=40) & (d>=2) & (r>0) & (r<16)
    return active, donor, dest


def changes(q, c, offset):
    a, d, t = assignment(q, offset)
    b, e, u = assignment(c, offset)
    drift = np.abs(q-c)
    focus = np.take_along_axis(drift, t[...,None], -1)[...,0]
    quantities = [a, b, a & b, a & b & (t == u), a & b & (t == u) & (d == e),
                  a & b & (d == u) & (t == e), b & ~a, a*focus, a*(drift.sum(-1)-focus)]
    return np.column_stack([z.reshape(len(q),-1).sum(1) for z in quantities])


def collect(metrics, groups):
    out = {}
    for k in (REAL,*FAKE,'pooled_fake'):
        rows = metrics[groups == k if k != 'pooled_fake' else groups != REAL]
        a,b,active,kept,same,reverse,new,pick,others = map(int,rows.sum(axis=0))
        check(a and b and b==active+new, 'flow')
        changed = rows[:,0] > 0
        out[k] = dict(n=len(rows), moves=a, crf_moves=b, crf_new=new, both=active,
                      same_receiver=kept/a, same_route=same/a, reverse=reverse/a,
                      receiver_drift=pick/a, other_drift=others/(3*a),
                      videos_moved=int(changed.sum()),
                      mean_clip_same=float(np.mean(rows[changed,4]/rows[changed,0])))
    return out


def positions(group_map):
    import torch
    banks = {}
    seals = json.loads((OLD/'balance1/receipt.json').read_bytes())['seals']
    for key in ['clean','crf32']:
        f = DATA/(key+'.pt')
        check(digest(f)==seals[key], key)
        pack = torch.load(f, map_location='cpu', weights_only=True, mmap=True)
        index = {r['sample_id']: i for i,r in enumerate(pack['rows'])}
        check(len(index)==len(pack['rows']) and group_map.keys()<=index.keys(), 'cache id')
        banks[key] = (pack['residual'].numpy(), np.array([index[k] for k in group_map]))
    result = defaultdict(list)
    for start in range(0,len(group_map),96):
        q,c = [units(images[idx[start:start+96]]) for images,idx in banks.values()]
        for name,offset in [('R',0),('S',3)]:
            result[name].append(changes(q,c,offset))
    return {k:collect(np.vstack(v),np.array(list(group_map.values()))) for k,v in result.items()}


def scores(groups, cal):
    receipt = json.loads((P/'receipt.json').read_bytes())
    for key, ext in [('summary','json'), ('scores','npz')]:
        check(digest(P/f'{key}.{ext}') == receipt['files'][key], key)
    table = json.loads((P/'summary.json').read_bytes())
    transitions, errors, n_hits = {}, [], 0
    with np.load(P/'scores.npz', allow_pickle=False) as z:
        ic, it = [{k:i for i,k in enumerate(z[v])} for v in ('ids','cids')]
        group = np.array(list(groups.values()))
        ix = [ic[k] for k in sorted(cal)]
        for view,index in [('clean',ic),('crf32',it)]:
            fired = {}
            for enc in 'DFZ':
                for route in 'IRS':
                    name = enc+route
                    ref = table[name][view]
                    x = z[name+'_'+view][[index[k] for k in groups]]
                    t = np.sort(z[name+'_clean'][ix])
                    real = np.sort(x[group==REAL])
                    auc = []
                    for k in FAKE:
                        y = x[group==k]
                        auc.append(float(np.mean((np.searchsorted(real,y,'left')+
                                                  np.searchsorted(real,y,'right'))/(2*len(real)))))
                    errors.append(abs(np.mean(auc) - ref['auc']))
                    for suffix,cut in [('',t[-51]),('1',t[-11])]:
                        flags = x > cut
                        if not suffix:
                            fired[name] = flags
                        for k in (*FAKE,REAL):
                            check(flags[group==k].sum() == ref['source'][k]['hits'+suffix], 'hits')
                            n_hits += 1
                        recall = np.mean([flags[group==k].mean() for k in FAKE])
                        errors.extend([abs(recall-ref['recall'+suffix]),
                                       abs(flags[group==REAL].mean()-ref['fpr'+suffix])])
            trans = {}
            for k in (REAL,*FAKE,'pooled_fake'):
                ixg = group == k if k != 'pooled_fake' else group != REAL
                a,b = fired['DI'][ixg],fired['DR'][ixg]
                trans[k] = dict(n=len(a), original=int(a.sum()), competition=int(b.sum()),
                                new=int((b&~a).sum()), lost=int((a&~b).sum()))
            transitions[view] = trans
    check(max(errors)<1e-10,'per-head differences')
    return dict(verified_hits=n_hits, checked=len(errors), maximum=max(errors),
                switches=transitions, receipt=digest(P/'receipt.json'))


if __name__ == '__main__':
    import sys
    check(digest(DATA/'cohort.jsonl')=='74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f','source')
    with (DATA/'cohort.jsonl').open() as f:
        rows = list(map(json.loads, f))
    check(len(rows)==len({r['ancestor_id'] for r in rows})==23557,'ancestors')
    groups = {r['sample_id']: r['generator'] or r['real_source'] for r in rows
              if r['split']=='development_test' and (r['generator'] or r['real_source']) in (*FAKE,REAL)}
    cal = [r['sample_id'] for r in rows if r['split']=='calibration' and not r['label']]
    check(len(groups)==8876 and len(cal)==1000, 'population')
    run = sys.argv[1]
    print(json.dumps({'positions':positions(groups)} if run=='positions' else scores(groups,cal), indent=2))
