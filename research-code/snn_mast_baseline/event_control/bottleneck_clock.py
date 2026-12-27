"""Exploratory: compare source transfer of frozen R1-R0 on exact step and matched motion."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import torch

from bottleneck_audit import Panel, SOURCES, REAL, VIEWS, require, verified
from bottleneck_refit import digest, SEALS
from coverage_train import save_json


def main(root):
    p = Panel(root)
    path = root/'snn_event_20261225_v1/data/clean.pt'
    require(digest(path)==SEALS['data/clean.pt'], 'cache')
    cache = torch.load(path, weights_only=True,map_location='cpu',mmap=True)
    rows = cache['rows']
    grid = np.quantile([r['mean_motion'] for r in rows if r['split']=='train' and r['label']==0],np.arange(1,10)/10)
    motion = {r['sample_id']:int(grid.searchsorted(r['mean_motion'])) for r in rows}
    require([motion[i] for i in p.dev]==p.bins.tolist(), 'same deciles')
    groups = {k:[] for k in ['pika',REAL,*SOURCES]}
    for r in rows:
        g = r['generator'] or r['real_source']
        if r['split']!='development_test' or g not in groups:
            continue
        ts = list(map(Fraction,r['native_pts']))
        if all(t-ts[0]==Fraction(j,8) for j,t in enumerate(ts)):
            groups[g].append(r['sample_id'])
    groups = {k:v for k,v in groups.items() if v}
    flat = sum(groups.values(),[])
    names = np.array([k for k,values in groups.items() for _ in values])
    bins = np.array([motion[i] for i in flat])
    counts = {k:np.bincount(bins[names==k],minlength=10) for k in groups}
    targets = [k for k in SOURCES if k in groups]
    require(len(targets)==7 and len(groups['pika'])==994 and len(groups[REAL])==63, 'eligible groups')
    # One common motion mix for all eight fake sources. No truth score is used here.
    overlap = np.minimum.reduce([counts[k] for k in ['pika',*targets]])
    require(overlap.sum()>0,'shared motion support')
    w = overlap/overlap.sum()
    out = dict(targets=targets,counts={k:x.tolist() for k,x in counts.items()},weights=w.tolist(),
               script=digest(Path(__file__)),rows={})
    for folder,row in json.loads(Path('runs.json').read_bytes()).items():
        if folder not in ['coverage1/p194_v2','input2/gpu_E0','input2/gpu_E1','input2/gpu_S','input2/linear']:
            continue
        d = root/'snn_bottleneck_20261227_v1/control'/folder
        receipt = json.loads(verified(d/'receipt.json',row['sha']).read_bytes())
        with np.load(verified(d/'scores.npz',receipt['scores']),allow_pickle=False) as scores:
            for k in receipt['runs']:
                if '_P_' in k:
                    continue
                cal = p.align(scores['ids'],scores[k+'_clean'],p.cal)
                out['rows'][k] = {}
                for v,idx in zip(VIEWS,['ids','cids'],strict=True):
                    pred = p.align(scores[idx],scores[k+'_'+v],flat)>np.sort(cal)[-51]
                    rates = {g:float(np.mean(pred[names==g])) for g in groups}
                    std = {g:float(sum(w[b]*np.mean(pred[(names==g)&(bins==b)]) for b in np.nonzero(w)[0]))
                           for g in ['pika',*targets]}
                    out['rows'][k][v] = dict(raw=rates,matched=std)
    save_json(Path('clock.json'),out)
    print('complete',digest(Path('clock.json')))


if __name__=='__main__':
    main(Path(sys.argv[1]))
