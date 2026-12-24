"""CPU streaming reduction. No maps, identities, or per-row scores in export/."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from collections import defaultdict
from time import perf_counter
import numpy as np
from ar6_core import (CELLS, CONDITIONS, KINDS, PAIRS, RUN, check, check_run, free, indices, label,
                      panel, read, report, sealed, sha, table, tier, view_index)


def trace_files(cell, admission, splits):
    p = RUN / 'models' / label(cell)
    receipt = sealed(p/'complete.json',admission['receipts'][label(cell)])
    check(receipt['pairs']==[list(pair) for pair in PAIRS] and receipt['conditions']==list(CONDITIONS), 'axes')
    step = {key:i for i,key in enumerate(receipt['steps'])}
    expected = splits['development_test']
    offset = 0
    for item in receipt['files']:
        if item['split']!='dev':
            continue
        f = p/item['name']
        sha(f,item['sha256'])
        with np.load(f,allow_pickle=False) as data:
            rows = data['rows']
            indices(rows,expected[offset:offset+len(rows)],'trace global order')
            offset += len(rows)
            arrays = {k:data[k] for k in ('step','mlp','mad','end','logits')}
        check(all(np.isfinite(v).all() for v in arrays.values()),'finite diagnostics')
        yield step,rows,arrays,receipt['t0']['replay']
    check(offset==len(expected),'missing chunks')


def reduce_trace(step,raw,cut):
    mad = raw['mad']
    check(np.all(mad>=0) and np.all(raw['end']>=0),'nonnegative differences')
    # Within each clip, differences are computed before averaging or pooling.
    layer = mad.mean(-1,dtype=float)
    joined = {key:layer[:,:,i] for key,i in step.items()}
    for key in ('gate','head'):
        joined[key+'_stats'] = sum(joined[key+'_'+k] for k in ('mean','max','sd'))/3
    for j,key in enumerate(('projection','logit')):
        joined[key] = raw['end'][:,:,j]
    left = np.array([CONDITIONS.index(k) for k,_ in PAIRS])
    right = np.array([CONDITIONS.index(k) for _,k in PAIRS])
    x,y = raw['logits'][:,left],raw['logits'][:,right]
    check(np.array_equal(joined['logit'],np.abs(x-y)),'logit trace')
    joined['decision5'] = ((x>cut[0])!=(y>cut[0])).astype(float)
    joined['decision1'] = ((x>cut[1])!=(y>cut[1])).astype(float)
    order = ['x','history','v','activation','fusion',*(f'block{i}' for i in range(1,9)),
             'gate_map','gate_stats','head_stats','projection','logit','decision5']
    # u is a side output. EMA and raw head statistics are parallel projection inputs.
    chain = np.stack([joined[k] for k in order],-1)>0
    prior = np.concatenate([np.zeros_like(chain[:,:,:1]),chain[:,:,:-1]],2)
    enter = chain & ~prior
    leave = prior & ~chain
    first = chain & (chain.cumsum(2)==1)
    last = chain & (chain[:,:,::-1].cumsum(2)[:,:,::-1]==1)
    blocks = np.stack([joined[k] for k in order],-1)
    diagnostics = np.stack([blocks,chain,enter,leave,first,last],-1)
    extra = ('u','gate_mean','gate_max','gate_sd','head_mean','head_max','head_sd','ema','decision1')
    side = np.stack([joined[k] for k in extra],-1)
    side_info = np.stack([side,side>0,*([np.zeros_like(side)]*4)],-1)
    for k in ('history','v','activation','u','fusion','gate_map','head_mean','ema'):
        # The signed step means below are stored separately from paired elementwise MAD.
        check(mad[:,:,step[k],:].shape[2]==8,'step axis')
    return order+list(extra), np.concatenate([diagnostics,side_info],2),len(order)


def main():
    start = perf_counter()
    check_run()
    admission = read(RUN/'admission12.json')
    views,parts = view_index()
    selected = np.zeros(4597,bool)
    selected[panel(989,views).ravel()] = True
    role = np.zeros(4597,int)
    role[panel(993,views)] = np.arange(3)[:,None]
    sha(RUN/'evaluation-support.npz',read(RUN/'inputs.json')['support']['evaluation'])
    with np.load(RUN/'evaluation-support.npz',allow_pickle=False) as data:
        bins = np.full(4597,-1)
        bins[data['rows']] = tier(data['moved'])
        actual = np.zeros(4597,bool)
        actual[data['rows']] = data['sham_changed']>0
    accum = {}
    primary = []
    for cell in CELLS:
        seed,d,arm = cell
        endpoint = defaultdict(list)
        for step,ids,arr,cut in trace_files(cell,admission,parts):
            names,diag,nmain = reduce_trace(step,arr,cut)
            for k,idx in enumerate([0,1,2] if d=='H' else [0,2,1]):
                take = selected[ids] & (role[ids]==idx)
                if not take.any():
                    continue
                key = (d,arm,KINDS[k])
                rows = ids[take]
                y = diag[take]
                mad = arr['mad'][take]
                z = arr['step'][take]
                act = arr['mlp'][take]
                # Structural zeros for no displacement and unalterable sham locations.
                check(not mad[bins[rows]==0,5].any() and not mad[~actual[rows],6].any() and
                      not y[bins[rows]==0,5,:,0].any() and not y[~actual[rows],6,:,0].any(),'inactive transport')
                check(not mad[:,4,:step['head_mean']].any(),'head intervention leaked upstream')
                for pair_i in (0,1,2,3,4,5,6):
                    from_t = [1,1,2,1,1,2,2][pair_i]
                    check(not mad[:,pair_i,:,:from_t].any(),'difference before intervention')
                pieces = [take.sum(),y.sum(0),mad.sum(0,dtype=float),(mad>0).sum(0),
                          z.sum(0,dtype=float),act.sum(0,dtype=float)]
                if key not in accum:
                    accum[key] = pieces
                else:
                    for i,piece in enumerate(pieces):
                        accum[key][i] += piece
                endpoint[k].append(y.sum(0))
        for k,seq in endpoint.items():
            group = np.sum(seq,0)
            for j,(left,right) in enumerate(PAIRS):
                primary.append(dict(seed=seed,source=d,arm=arm,role=KINDS[k],contrast=left+'-'+right,
                                    **{name:int(group[j,h,1]) for h,name in enumerate(names)}))
    output,temporal,activity = [],[],[]
    for (d,a,role_name),(n,diag,total,changed,value,mlp) in sorted(accum.items()):
        check(n==2967,'three-seed layer denominator')
        base = dict(source=d,arm=a,role=role_name,n=n)
        for j,(left,right) in enumerate(PAIRS):
            contrast = left+'-'+right
            for h,name in enumerate(names):
                m,c,e,l,first,last = diag[j,h]
                output.append(dict(**base,contrast=contrast,stage=name,mean_abs=m/n,changed=int(c),
                       enter=int(e) if h<nmain else None,leave=int(l) if h<nmain else None,
                       first=int(first) if h<nmain else None,last=int(last) if h<nmain else None))
            for name in ('x','history','v','activation','u','fusion','block8','gate_mean','gate_max','gate_sd',
                         'head_mean','head_max','head_sd','ema'):
                h = step[name]
                temporal.append(dict(**base,contrast=contrast,stage=name,
                     **{f'changed{t}':int(v) for t,v in enumerate(changed[j,h])},
                     **{f'mad{t}':v/n for t,v in enumerate(total[j,h])}))
        for j,mode in enumerate(CONDITIONS):
            for key in ('x','history','v','activation','u','gate_mean','gate_max','gate_sd','ema','mlp'):
                z = mlp[j] if key=='mlp' else value[j,step[key]]
                activity.append(dict(**base,method=mode,stage=key,**{f'v{t}':v/n for t,v in enumerate(z)}))
    exports = {k:table(RUN/'export'/(k+'.csv'),v) for k,v in [('layers',output),('layers_by_seed',primary),
               ('steps',temporal),('activity',activity)]}
    report(RUN/'layers.json',dict(commit=RUN.name,status='pass',exports=exports,seconds=perf_counter()-start,free_bytes=free()))
    print('Layer trace checks passed',flush=True)


if __name__=='__main__':
    main()
