"""Recount P0's motion-only CRF32 recall intervals without the P0 estimation code."""
import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from next_misses import stamped
from next_reference import check, load_scores


def data(root, bundle):
    p = root/'snn_event_next_20261226_v1/p0'
    inv = json.loads(stamped(p/'inventory1/receipt.json',
                            '509061ccb922b73b01fd2953d2380a010fc833944cb0504b15804f218a49b027'))
    comp = json.loads(stamped(p/'diagnostic1/receipt.json',
                             'ae5bc84f413715f8bb7c9e9d73849b5f0d747620334d4b2634f3016cba455664'))
    roster = json.loads(stamped(p/'inventory1/subjects.json',inv['files']['subjects']))
    old = {k:json.loads(stamped(p/'diagnostic1'/(k+'.json'),comp['files'][k]))['motion']
           for k in ['intervals','points']}
    rows, views = load_scores(root,bundle)
    cal = sorted(k for k,r in rows.items() if r['split']=='calibration')
    dev = [r['id'] for r in roster]
    check(len(cal)==1000 and len(set(dev))==len(dev)==8876,'rosters')
    cache = root/'snn_event_20261225_v1/data/clean.pt'
    with cache.open('rb') as f:
        check(hashlib.file_digest(f,'sha256').hexdigest() ==
              '138527c09555203cf9b53f893c313d4cec7b8c4ad6e081db236b214dc4386380', 'clean cache')
    meta = torch.load(cache,weights_only=True,map_location='cpu',mmap=True)['rows']
    motion = {r['sample_id']:r['mean_motion'] for r in meta}
    check(len(meta)==len(rows) and motion.keys()==rows.keys(), 'motion IDs')
    train = [motion[i] for i,r in rows.items() if r['split']=='train' and r['label']==0]
    check(len(train)==6000,'training reference')
    edges = np.percentile(train,range(10,100,10))
    for r in roster:
        item = rows[r['id']]
        check(item['split']=='development_test' and r['name']==(item['generator'] or item['real_source'])
              and motion[r['id']]==r['motion'] and (edges<r['motion']).sum()==r['bin'], 'source')
    path = root/'snn_event_match_20261226_v1/align1/scores.npz'
    stamped(path,bundle['seals']['align1'])
    matrices = []
    with np.load(path,allow_pickle=False) as z:
        for v,ids,key in [('clean',cal,'ids'),('crf32',dev,'cids')]:
            positions = {k:j for j,k in enumerate(z[key])}
            ix = [positions[k] for k in ids]
            order,d,s = views[v]
            index = {k:j for j,k in enumerate(order)}
            jx = [index[k] for k in ids]
            heads = [z[f'{a}_{b}_{v}'][ix] for a in ('D17','F')
                     for b in ['RPX','shift0','shift1','shift2']]
            check(np.array_equal(heads[0],d[jx]),'reference D')
            matrices.append(np.stack([*heads,s[jx]]))
    return roster,old,*matrices


def audit(root,bundle):
    roster,ref,cal,test = data(root,bundle)
    # Each fake clip belongs to one generator and one bin. Compute per-cell
    # probabilities using integer histograms, without looping over scores by source.
    cfg = bundle['config']
    bins = np.array([r['bin'] for r in roster])
    names = np.array([r['name'] for r in roster])
    fake = names != cfg['real']
    cell = bins[fake]+10*np.array([cfg['sources'].index(k) for k in names[fake]])
    cross = np.bincount(cell,minlength=90).reshape(9,10)
    mass = np.minimum(cross,np.bincount(bins[~fake],minlength=10))
    check(mass.sum(1).min()>=20,'motion overlap')
    share = (mass/mass.sum(1,keepdims=True)/9).ravel()[cell]
    test = test[:,fake]

    def flags(c):
        # The affine offset and common positive factor cancel in the mixture cut.
        ratio = c[0].std()/c[-1].std()
        scores = np.vstack((test,test[0]+ratio*test[-1]))
        cuts = np.vstack((c,c[0]+ratio*c[-1]))
        return scores > np.partition(cuts,-51,axis=1)[:, -51,None]

    def contrasts(hits,weight):
        v = hits @ weight
        d = v[0]-v[1:4].mean()
        f = v[4]-v[5:8].mean()
        return [d,f,d-f,v[0]-v[4],v[-1]-v[-2]]

    fixed = flags(cal)
    point = contrasts(fixed,share/np.bincount(cell)[cell])
    seed, draws = 2026122617, 4000
    rng = np.random.default_rng(seed)
    samples = np.empty((draws,2,len(point)))
    for i in range(draws):
        w = rng.standard_exponential(len(roster))[fake]
        weight = share*w/np.bincount(cell,weights=w)[cell]
        c = cal[:,rng.integers(1000,size=1000)]
        samples[i] = [contrasts(fixed,weight),contrasts(flags(c),weight)]
    lo,hi = np.percentile(samples,[2.5,97.5],axis=0)
    gaps, result = [], {}
    for j,key in enumerate(['D_align','F_align','align_interaction','D-F','mixD-sem']):
        a = ref['points']['macro'][key]['crf32']['recall']
        b = ref['intervals'][key]['crf32']['recall']
        item = result[key] = dict(point=float(point[j]))
        gaps.append(abs(point[j]-a))
        for i,name in enumerate(['fixed','recal']):
            item[name] = [float(lo[i,j]),float(hi[i,j])]
            gaps.extend(abs(np.array(item[name])-b[name]))
    check(max(gaps)<1e-10,'P0 motion reproduction')
    return dict(level='motion',metric='crf32_recall',seed=seed,draws=draws,
                verified=len(gaps),max_abs=float(max(gaps)),results=result)


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]),json.load(sys.stdin)),indent=2,allow_nan=False))
