"""CPU-only synthetic contract test: reordered views, label flows, direct paired draws."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'research-code/snn_mast_baseline/event_control'))
import event_probes as p
import numpy as np
import torch
from common import canonical


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(216)
    tensor = rng.random((278,8,7,14,14),dtype=np.float32)
    tensor[:,0] = 0
    matrix = p.stats(torch.from_numpy(tensor))
    for mask,keep in [('100',[0,1,2]), ('010',[3,4]), ('001',[5,6]), ('101',[0,1,2,5,6])]:
        r = tensor[:,:,keep].astype(float)
        expected = np.concatenate((r.mean((-1,-2)), r.std((-1,-2))),axis=-1).reshape(len(r),-1)
        np.testing.assert_allclose(matrix[:,p.columns(mask)],expected,atol=1e-12)
    tensor[0,0,0,0,0] = 1
    with np.testing.assert_raises(ValueError):
        p.stats(torch.from_numpy(tensor))
    with np.testing.assert_raises(ValueError):
        p.align(['a','a'],['a'])

    rows = {}
    def add(source, split, n):
        for i in range(n):
            sid = f'k{len(rows):05}'
            rows[sid] = dict(split=split, ancestor_id=f'a{len(rows):05}',
                             real_source=source if source==p.REAL else '',
                             generator='' if source==p.REAL else source, mean_motion=i%10)
    add(p.REAL,'train',150)
    add(p.SEEN,'train',150)
    add(p.REAL,'calibration',1000)
    for i,g in enumerate(p.SOURCES):
        add(g,p.DEV,60 if i==0 else i+13)
    ids = list(rows)
    dev = [i for i in ids if rows[i]['split']==p.DEV]
    cids = dev[:-1][::-1]  # Omit only a mixed-group sample; reverse all transcode rows.
    cal = [i for i in ids if rows[i]['split']=='calibration']
    sets = dict(clean=dev, clean_crf32=sorted(cids),crf32=sorted(cids),calibration=cal)
    train = np.array([rows[i]['split']=='train' for i in ids])
    target = np.r_[np.zeros(150),np.ones(150)]
    x = rng.normal(size=(len(ids),112))
    x[:,:14] = 0
    x[:,14] += 1.2*np.asarray([p.name(rows[i])!=p.REAL for i in ids])
    y = x[p.align(ids,cids)] + rng.normal(0,.3,(len(cids),112))
    y[:,:14] = 0
    model,_ = p.fit(x[train],target)
    frozen = dict(statistics=p.predict(x,model),semantic=rng.normal(size=len(ids)))
    transformed = dict(statistics=p.predict(y,model),semantic=rng.normal(size=len(cids)))
    anchor = {}
    for key in ('clean','clean_crf32','crf32'):
        index,ref = (cids,transformed) if key=='crf32' else (ids,frozen)
        label = np.array([p.name(rows[i]) for i in sets[key]])
        anchor[key] = {m:p.evaluate(ref[m][p.align(index,sets[key])],label,
                                    p.cutoffs(frozen[m][p.align(ids,cal)])) for m in p.HEADS}
    with patch.object(p,'read',return_value=anchor), patch.object(p,'free',return_value=None):
        q,models,summary,replay = p.fit_all(rows,sets,ids,cids,train,target,np.arange(.5,9),frozen,
                                           transformed,x,y)
    settings = {'resamples':21,'rng':997}
    res = p.intervals(q,rows,ids,cids,settings)
    canonical([models,summary,replay,res])
    assert replay['clean']['max_abs']==replay['crf32']['max_abs']==0
    # Independent simulation, using repeated indices rather than multiplicity vectors.
    sampler = np.random.default_rng(settings['rng'])
    def draw(seq):
        idx = sampler.integers(len(seq),size=(settings['resamples'],len(seq)))
        return np.asarray(sorted(seq))[idx]
    groups = [draw([i for i in cids if p.name(rows[i])==g]) for g in (p.REAL,*p.HELD)]
    sampled = draw(cal)
    outcomes = {}
    for mask in p.MASKS:
        clean,crf = (dict(zip(names,q[v+mask])) for names,v in [(ids,'clean_'),(cids,'crf_')])
        fixed = summary[mask]['threshold']
        for g in p.SOURCES:
            ordered = [i for i in cids if p.name(rows[i])==g]
            failures = sum((clean[i]>fixed)==(g!=p.REAL) and (crf[i]>fixed)!=(g!=p.REAL)
                           for i in ordered)
            assert summary[mask]['transitions'][g]['added_error']==failures
        cuts = np.sort(np.vectorize(clean.get)(sampled),axis=1)[:,-51,None]
        array = np.empty((2,2,2,len(cuts)))
        for j,s in enumerate((clean,crf)):
            for k,cut in enumerate((fixed,cuts)):
                rates = np.array([(np.vectorize(s.get)(ix)>cut).mean(1) for ix in groups])
                array[j,k] = [rates[0],rates[1:].mean(0)]
        outcomes[mask] = array
    for tag in p.CONTRASTS:
        a,b = tag.split('-')
        outcomes[tag] = outcomes[a]-outcomes[b]
    checked = 0
    for tag,z in outcomes.items():
        for view,arr in zip(('clean','crf32','crf32_minus_clean'),(z[0],z[1],z[1]-z[0])):
            for k,kind in enumerate(('frozen','recalibrated')):
                for j,metric in enumerate(('fpr','recall')):
                    np.testing.assert_allclose(res[tag][view][metric][kind],
                                               np.percentile(arr[k,j],[2.5,97.5]),atol=1e-12)
                    checked += 2
    print('checks passed: feature groups, reordered IDs, transitions and interval bounds:',checked)


if __name__ == '__main__':
    main()
