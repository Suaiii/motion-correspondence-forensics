"""Post-fit diagnostics only. No candidate fitting, recalibration or holdout data."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from bottleneck_audit import Panel, REAL, SOURCES, VIEWS, require
from bottleneck_refit import digest
from bottleneck_review import load, recipe, Draws
from coverage_train import save_json
from input_motion import structural, block_flow
from match_pair_review import equal_fpr_recall, auc_fake_vs_real


def motion(ctrl, panel, plan):
    d = ctrl/'input2/motion2'
    report = json.loads((d/'receipt.json').read_bytes())
    require(digest(d/'receipt.json')==plan['input2/motion2']['sha'], 'motion binding')
    summary = {}
    for v, n in [('clean',23557),('crf32',10544)]:
        raw = {}
        for i in range(0,n,report['settings']['shard']):
            name = f'{v}_{i}.npz'
            receipt = json.loads((d/f'{v}_{i}.json').read_bytes())
            require(digest(d/name)==report['files'][name]==receipt['sha'] and receipt['zero_max']==0,
                    'motion zero alignment')
            with np.load(d/name,allow_pickle=False) as data:
                raw.update(zip(data['ids'].tolist(),data['stats'].astype(np.float64),strict=True))
        require(len(raw)==n, v+' complete')
        stats = np.stack([raw[i] for i in panel.dev])
        require((stats[:,4]<=stats[:,3]+1e-8).all(), 'fitted low-frequency error')

        def group(ix):
            z,e,s,lo,aligned,nz,sham = stats[ix].mean(0)
            return dict(n=int(ix.sum()), nonzero=nz, shifted_different=sham, low_drop=1-aligned/lo,
                        structure_drop=1-e/z, shifted_drop=1-s/z, zero=z, corrected=e, shifted=s)
        summary[v] = dict(held=group(panel.fake), real=group(~panel.fake), slow=group(panel.low),
                          sources={k:group(panel.group==k) for k in SOURCES})
    cfg = report['settings']['e1']
    torch.manual_seed(4967)
    rgb = torch.rand(1,3,224,224)
    for dy,dx in [(0,0),(2,0),(-2,2),(0,-2)]:
        x = torch.stack([torch.roll(rgb,(dy*i,dx*i),(-2,-1)) for i in range(8)],1)
        flow,_,_ = block_flow(x[:,:,1],cfg)
        correct = torch.tensor([-dy,-dx])[None,:,None,None]
        residual = structural(x,cfg)['E1'][:,:,:,1:-1,1:-1]
        require((flow[:,:,1:-1,1:-1]==correct).all() and residual.abs().max()==0., 'translation')
    return summary


def transitions(old, new, panel):
    result = {}
    a = new & ~old
    b = ~new & old
    for k,ix in [('all',np.ones(len(panel.dev),bool)),('bottom',panel.bins==0),
                 ('middle',(panel.bins>0)&(panel.bins<9)),('top',panel.bins==9)]:
        def count(t):
            return np.mean([panel.counts(row & ix) for row in t],0).tolist()
        result[k] = dict(n=panel.counts(ix),added=count(a),lost=count(b))
    return result


def check(panel, table, prior):
    # Independent, direct replications on a small set of draws check the prefix estimator.
    for k,(cal,dev) in table.items():
        cut = sorted(cal,reverse=True)[50]
        require(prior[k]['cut']==cut,'cut')
        for v,s in zip(VIEWS,dev,strict=True):
            p = prior[k][v]
            r = s[~panel.fake]
            fake = [s[panel.group==g] for g in SOURCES]
            eq = np.mean([equal_fpr_recall(r,t) for t in fake])
            auc = np.mean([auc_fake_vs_real(r,t) for t in fake])
            hits = [int((t>cut).sum()) for t in fake]
            recall = np.mean([np.mean(t>cut) for t in fake])
            require(hits==p['hits'] and np.mean(r>cut)==p['fpr'] and np.mean(s[panel.low]>cut)==p['low']
                    and max(abs(p['equal']-eq),abs(p['recall']-recall),abs(p['auc']-auc))<1e-12, 'metric')
    sample = ['D_P6','D_M_29','D_L_43','E1_R0_D','E1_R1_D_17','S_R1_F_43']
    draws = Draws(panel,765443,24)
    for key in sample:
        cal,dev = table[key]
        arr = draws.resample(cal,dev)
        for j in draws.draw:
            cut = sorted(cal,reverse=True)[50]
            recal = sorted(np.repeat(cal,draws.cal[:,j]),reverse=True)[50]
            for v,s in enumerate(dev):
                *fake,r = [np.repeat(s[ix],w[:,j]) for ix,w in draws.groups]
                expected = [np.mean([np.mean(t>q) for t in fake]) for q in (cut,recal)]
                expected += [np.mean([equal_fpr_recall(r,t) for t in fake]),np.mean(r>cut),np.mean(r>recal)]
                require(np.max(abs(arr[v,:,j]-expected))<1e-12, 'resampling check')
    return dict(views=2*len(table),extra_draws=len(draws.draw),subset=sample)


def group_scores(panel, table, line, tag, arm):
    rows = recipe(line,arm)[tag]
    return np.array([table[k][1]>np.sort(table[k][0])[-51] for k in rows])


def main(root, manifest=Path('runs.json'), result=Path('result.json')):
    torch.set_num_threads(2)
    ctrl = root/'snn_bottleneck_20261227_v1/control'
    plan = json.loads(manifest.read_bytes())
    report = json.loads(result.read_bytes())
    require(digest(manifest)==report['manifest'], 'analysis provenance')
    panel = Panel(root)
    table = {}
    for folder,row in plan.items():
        if (ctrl/folder/'scores.npz').exists():
            table.update(load(ctrl/folder,panel,row['sha']))
    out = dict(program=digest(Path(__file__)), result=digest(result),
               motion=motion(ctrl,panel,plan), check=check(panel,table,report['points']))
    for arm in ('D','F'):
        for line, old, new in [('A','P6','L'),('B','E0_R0','E1_R0'),('B','E0_R1','E1_R1'),
                               ('B','E0_R1','S_R1'),('B','S_R1','E1_R1')]:
            a, b = [group_scores(panel,table,line,t,arm) for t in (old,new)]
            out[arm+'_'+new+'-'+old] = {v:transitions(a[:,j], b[:,j], panel) for j,v in enumerate(VIEWS)}
    save_json(Path('diagnosis.json'),out)
    print('complete',digest(Path('diagnosis.json')))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
