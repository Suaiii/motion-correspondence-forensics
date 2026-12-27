"""Cross-check P0 without importing the primary analysis; same author, no new endpoint."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import json
import hashlib
import io
import numpy as np


def audit(root,cfg,commit):
    checks, counts, census = [],{},{}
    trial = root/cfg['run']
    def data(path,sha):
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=sha:
            raise ValueError(path)
        return payload
    def archived(k,h):
        p = trial/k
        rec = json.loads(data(p/'receipt.json',h))
        return {m:json.loads(data(p/(m+'.json'),v)) for m,v in rec['files'].items()}
    def record(x,y):
        if not abs(x-y)<1e-10:
            raise ValueError((x,y))
        checks.append(float(abs(x-y)))
    inv = archived('inventory1','509061ccb922b73b01fd2953d2380a010fc833944cb0504b15804f218a49b027')
    out = archived('diagnostic1','ae5bc84f413715f8bb7c9e9d73849b5f0d747620334d4b2634f3016cba455664')['points']
    rows = inv['subjects']
    ids = [x['id'] for x in rows]
    cr = data(root/cfg['materials']/'data/cohort.jsonl',cfg['seals']['cohort'])
    cal = {x['sample_id'] for x in map(json.loads,cr.splitlines()) if x['split']=='calibration'}
    if len(cal)!=1000:
        raise ValueError('missing calibration')
    keys = ['D17_RPX','F_RPX']+[k+'_shift'+str(i) for k in ['D17','F'] for i in range(3)]
    with np.load(io.BytesIO(data(root/cfg['scores']/'align1/scores.npz',cfg['seals']['align1'])),allow_pickle=False) as z:
        all_data = {}
        for v,field in [('clean','ids'),('crf32','cids')]:
            lookup = {k:i for i,k in enumerate(z[field])}
            vdata = np.column_stack([z[k+'_'+v] for k in keys])
            if v=='clean':
                calib = vdata[[lookup[k] for k in cal]]
                thresholds = np.partition(calib,[949,989],axis=0)[[949,989]]
            view = vdata[[lookup[k] for k in ids]]
            all_data[v] = view, (view>thresholds[0]), (view>thresholds[1])
    masks = {}
    for mode in ('strict_motion','strict','coarse_motion','motion','unconditional'):
        cells = defaultdict(lambda:defaultdict(list))
        for i,r in enumerate(rows):
            w,h = r['width'],r['height']
            motion = sum(r['motion']>edge for edge in inv['inventory']['edges'])
            fps = Fraction(r['fps'])
            grid = (w,h,fps,r['codec'],r['pix_fmt'])
            coarse = (sum(min(w,h)>=e for e in cfg['short_edge']),sum(w/h>=e for e in cfg['aspect_ratio']),
                      (fps.numerator*2+fps.denominator)//(2*fps.denominator), r['codec'],r['pix_fmt'],motion)
            key = {'strict_motion':grid+(motion,), 'strict':grid,'coarse_motion':coarse,'motion':(motion,),'unconditional':()}[mode]
            cells[key][r['name']].append(i)
        counts[mode]={}
        for name in cfg['source_names']:
            matched = [(a[cfg['real']],a[name]) for a in cells.values() if cfg['real'] in a and name in a]
            mass = sum(min(len(r),len(f)) for r,f in matched)
            record(mass,inv['support'][mode]['sources'][name]['mass'])
            if mass<cfg['min_mass']:
                continue
            check_target=out[mode]['by_source'][name]
            # Independent explicit pair counting, including half of ties.
            wr,wf = np.zeros((2,len(rows)))
            for r,f in matched:
                q = min(len(r),len(f))/mass
                wr[r] = q/len(r)
                wf[f] = q/len(f)
            masks[(mode,name)] = wr,wf
            counts[mode][name] = {}
            if mode in ('strict_motion','coarse_motion'):
                census[mode+'/'+name] = {tag:dict(Counter(f"{r['width']}x{r['height']}@{r['fps']}/{r['codec']}/{r['pix_fmt']}" for i,r in enumerate(rows) if weight[i]>0).most_common(10))
                                         for tag,weight in [('real',wr),('fake',wf)]}
            for v,(view,flag,flag1) in all_data.items():
                counts[mode][name][v] = {k:dict(n=int((wt>0).sum()),flags=flag[wt>0].sum(axis=0).tolist()) for k,wt in [('real',wr),('fake',wf)]}
                values = {'recall':wf@flag,'fpr':wr@flag,'recall1':wf@flag1,'fpr1':wr@flag1}
                if mode!='unconditional':
                    a = np.zeros(len(keys))
                    for r,f in matched:
                        q = min(len(r),len(f))/mass
                        dif = view[f,None,:]-view[None,r,:]
                        a += q*((dif>0).mean((0,1))+.5*(dif==0).mean((0,1)))
                    values['within_auc']=a
                for k,u in values.items():
                    for h in ('D','F'):
                        j = int(h=='F')
                        record(u[j],check_target[h][v][k])
                        record(u[j]-u[2+3*j:5+3*j].mean(),check_target[h+'_align'][v][k])
    for level in inv['support']:
        for j,side in enumerate(('real','fake')):
            ww = np.sum([x[j] for (lvl,src),x in masks.items() if lvl==level],axis=0)
            record(1/np.sum((ww/ww.sum())**2),inv['support'][level][side+'_ess'])
    return dict(assignment='recount_only',commit=commit,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                keys=keys,raw_counts=counts,most_common_formats=census,n_checks=len(checks),max_abs=max(checks),verified=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs',type=Path,default=Path('/root/autodl-tmp/cvpr27/runs'))
    ap.add_argument('--cfg',type=Path,required=True)
    ap.add_argument('--commit',required=True)
    a=ap.parse_args()
    cfg=json.loads(a.cfg.read_text())
    result=audit(a.runs,cfg,a.commit)
    path=a.runs/cfg['run']/'recount1.json'
    with path.open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    print(result['n_checks'],result['max_abs'],hashlib.sha256(path.read_bytes()).hexdigest())
