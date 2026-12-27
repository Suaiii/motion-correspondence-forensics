"""CPU source-coverage study. Separate stages so that only audited train rows can enter the mix."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from bottleneck_refit import SEALS, digest, features, fit, require


def ordered(cfg, seed, group, keys):
    def key(i):
        tag = f"{cfg['prefix']}:{seed}:{group}:{i}"
        return hashlib.sha256(tag.encode()).digest()
    return sorted(keys, key=key)


def save_json(path, data):
    with path.open('x') as out:
        json.dump(data, out, sort_keys=True, allow_nan=False, separators=(',', ':'))
        out.write('\n')


def get_base(root, dst, cfg):
    roster = root/'snn_event_20261225_v1/data/cohort.jsonl'
    require(digest(roster) == SEALS['data/cohort.jsonl'], 'cohort digest')
    rows = {r['sample_id']: r for r in map(json.loads, roster.read_text().splitlines())}
    require(len(rows) == 23557, 'cohort length')
    materials = {}
    for view in ['clean', 'crf32']:
        src = roster.with_name(view+'.pt')
        require(digest(src) == SEALS['data/'+src.name], view+' digest')
        data = torch.load(src, weights_only=True, map_location='cpu', mmap=True)
        order = [r['sample_id'] for r in data['rows']]
        require(len(order) == len(set(order)) == len(data['residual']), 'row uniqueness')
        for r in data['rows']:
            require(all(r[k] == rows[r['sample_id']][k] for k in ('ancestor_id','label','split','real_source',
                        'generator','native_pts','expected_sha256')), 'identity')
        if view == 'clean':
            require(set(order) == set(rows), 'full cohort')
            motion = {r['sample_id']:r['mean_motion'] for r in data['rows']}
        else:
            dev = {i for i in rows if rows[i]['split']=='development_test'}
            missing = dev.difference(order)
            require(len(order) == 10544 and not set(order)-dev and len(missing)==13
                    and all(rows[i]['generator']=='WildScrape' for i in missing), 'CRF IDs')
        materials[view] = (order, data['residual'].numpy())
    for arm in cfg['arms']:
        for view, (ids, data) in materials.items():
            print('encode', arm, view, len(data), flush=True)
            arr = np.lib.format.open_memmap(dst/f'{arm}_{view}.npy', mode='w+', dtype='float64', shape=(len(data),1288))
            for i in range(0,len(data),96):
                arr[i:i+96] = features(data[i:i+96],arm)
            arr.flush()
            del arr
    save_json(dst/'roster.json', dict(clean=materials['clean'][0], crf32=materials['crf32'][0],
              real={i:motion[i] for i,r in rows.items() if r['split']=='train' and r['label']==0},
              pika=[i for i,r in rows.items() if r['split']=='train' and r['generator']=='pika' and r['label']==1]))
    save_json(dst/'base.json', {f.name:digest(f) for f in [dst/'roster.json',*dst.glob('*.npy')]})


def run_train(root, cfg, dst, work, m, extra=None):
    seals = json.loads((dst/'base.json').read_bytes())
    require(len(seals) == 5 and all(digest(dst/key)==sha for key,sha in seals.items()), 'feature seals')
    r = json.loads((dst/'roster.json').read_bytes())
    real, pika = r['real'],r['pika']
    require(len(real) == len(pika) == 6000 and not set(real).intersection(pika), 'train sources')
    pos = {k:j for j,k in enumerate(r['clean'])}
    references = root/'snn_event_match_20261226_v1/balance1/scores.npz'
    require(digest(references) == SEALS['balance1/scores.npz'], 'anchor seal')
    old = np.load(references, allow_pickle=False)
    scores = dict(ids=np.array(r['clean']),cids=np.array(r['crf32']))
    require(all(np.array_equal(scores[k], old[k]) for k in scores), 'anchor order')
    runs = {}
    for arm in cfg['arms']:
        x,y = [np.load(dst/f'{arm}_{v}.npy', mmap_mode='r', allow_pickle=False) for v in ['clean','crf32']]
        if extra is not None:
            groups, matrices = extra
            addition = {k:features(v,arm) for k,v in matrices.items()}
        for seed in cfg['seeds']:
            a = ordered(cfg,seed,'real',real)
            b = ordered(cfg,seed,'pika',pika)
            if extra is None:
                recipes = [('P',3*m,3*m)]
                if seed == cfg['seeds'][0]:
                    recipes.insert(0,('P6',6000,6000))
            else:
                recipes = [('M',3*m,m),('L',6000,6000-2*m)]
                chosen = ordered(cfg,seed,'unit',groups)[:2*m]
                supplement = [groups[k][int(i>=m)] for i,k in enumerate(chosen)]
                extra_x = np.vstack([addition[role][j] for role,j,_ in supplement])
            for label,n,nb in recipes:
                key = arm+'_'+label+('' if label=='P6' else '_'+str(seed))
                train = a[:n]+b[:nb]
                xt = x[[pos[k] for k in train]]
                if extra is not None:
                    xt = np.row_stack((xt, extra_x))
                    train.extend([i for _,_,i in supplement])
                require(len(set(train)) == len(xt) == n*2, 'training volume')
                target = np.r_[np.zeros(n), np.ones(n)]
                motion = np.array([real[i] for i in a[:n]])
                low = motion <= np.quantile(motion,.1)
                w = np.where(low, low.sum(), (~low).sum())**-.5
                w = np.r_[w/w.mean(),np.ones(n)]/len(xt)
                print(key,'training',n,nb,'low',int(low.sum()),flush=True)
                model, info = fit(xt,target,w)
                mu,sd,beta = model
                np.savez(work/(key+'.npz'), mu=mu,sd=sd,beta=beta,train=np.array(train),sample_weight=w)
                for view,data in [('clean',x),('crf32',y)]:
                    z = ((data-mu)/sd)@beta[:-1]+beta[-1]
                    require(np.isfinite(z).all(),key+' score')
                    scores[key+'_'+view] = z
                    if label == 'P6':
                        err = float(abs(z-old[arm+'_trace_rare_'+view]).max())
                        require(err<1e-8, 'P6 anchor')
                        info[view+'_anchor_error'] = err
                runs[key] = dict(info,real=n,pika=nb,h=(n-nb)//2,w=(n-nb)//2,
                                 low=int(low.sum()),model=digest(work/(key+'.npz')))
                print(key,'complete',flush=True)
    np.savez(work/'scores.npz', **scores)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs',type=Path)
    p.add_argument('config',type=Path)
    p.add_argument('--m',type=int,default=199)
    p.add_argument('--build',action='store_true')
    args = p.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_bytes())
    dst = args.runs/cfg['run']
    work = dst/('p'+str(args.m)+'_v2')
    work.mkdir(parents=True,exist_ok=False)
    if args.build:
        require(not (dst/'base.json').exists() and not list(dst.glob('*.npy')), 'refuse overwrite')
        get_base(args.runs,dst,cfg)
    runs = run_train(args.runs,cfg,dst,work,args.m)
    save_json(work/'receipt.json', dict(script=digest(Path(__file__)),config=digest(args.config),
              base=digest(dst/'base.json'),m=args.m,runs=runs,scores=digest(work/'scores.npz'),
              elapsed_s=time.monotonic()-start,verified=True))
    print('verified',digest(work/'receipt.json'),flush=True)


if __name__ == '__main__':
    main()
