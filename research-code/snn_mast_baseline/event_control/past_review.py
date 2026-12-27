"""Paired, source-balanced evaluation from saved scores; no refitting or model selection."""
import csv
from pathlib import Path
import sys
import json
import hashlib

import numpy as np
from bottleneck_audit import Panel, SOURCES, VIEWS, require, verified
from bottleneck_review import Draws, point, summary, transitions


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root, cfg, spec, receipt, panel):
    ctrl = root/cfg['control']
    path = ctrl/cfg['run']/spec['events_dir']
    doc = json.loads(verified(path/'receipt.json',sha(receipt)).read_bytes())
    require(doc['settings']==cfg and doc['spec']==spec and doc['verified'], 'receipt')
    subjects = [json.loads(x) for x in (root/cfg['base']/'cohort.jsonl').read_text().splitlines()]
    pika = [i['sample_id'] for i in subjects if i['generator']=='pika' and i['split']=='development_test']
    require(len(pika)==1000 and not set(pika)&set(panel.dev), 'Pika holdout')
    table,pts,hits = {},{},{}
    for file,seal,keys in [(ctrl/cfg['anchor'],cfg['anchor_sha'],['D_P6','F_P6']),
                           (path/'scores.npz',doc['scores'],doc['runs'])]:
        with np.load(verified(file,seal),allow_pickle=False) as b:
            for key in keys:
                cal = panel.align(b['ids'],b[key+'_clean'],panel.cal)
                def both(sub):
                    return np.stack([panel.align(b[i],b[key+'_'+v],sub)
                                     for i,v in zip(('ids','cids'),VIEWS,strict=True)])
                table[key] = cal,both(panel.dev)
                out,hits[key] = point(panel,*table[key])
                for v,z in zip(VIEWS,both(pika),strict=True):
                    out[v]['pika'] = float((z>out['cut']).mean())
                pts[key] = out
    return table,pts,hits


def endpoints(panel,cfg,table,pts,hits,draws):
    joint = ~(hits['D_P6'] | hits['F_P6']).any(0)
    require(panel.counts(joint)==[2462,1848], 'anchor overlap')
    sizes = np.array([(panel.group==g).sum() for g in SOURCES])
    keys = {k:[k]*3 for k in ('D_P6','F_P6')}
    for k in sorted({t.rsplit('_',1)[0] for t in table if t not in keys}):
        keys[k] = [f'{k}_{s}' for s in cfg['seeds']]
    require(set(table)=={v for row in keys.values() for v in row}, 'all tag names')
    boot,raw,stats,pred,by_source = {},{},{},{},{}
    for name,tags in keys.items():
        pred[name] = np.array([hits[k] for k in tags])
        series = [[pts[k][v] for v in VIEWS] for k in tags]
        def collect(fields):
            return np.array([[[z[field] for field in fields] for z in pair] for pair in series])
        raw[name] = collect(['recall','recall','equal','fpr','fpr'])
        by_source[name] = np.array([[z['hits'] for z in pair] for pair in series]).mean(0)/sizes
        stats[name] = dict(cut=[pts[k]['cut'] for k in tags], tags=tags, source=by_source[name].tolist(),
                           common_both=np.mean([panel.counts(h.all(0)&joint) for h in pred[name]],0).tolist(),
                           common_crf=np.mean([panel.counts(h[1]&joint) for h in pred[name]],0).tolist())
        for field in ['recall','equal','auc','fpr','low','pika']:
            stats[name][field] = collect([field]).mean(0)[:,0].tolist()
        if len(set(tags))==1:
            boot[name] = draws.resample(*table[tags[0]])
        else:
            boot[name] = np.einsum('si,svmi->vmi',draws.seed,np.stack([draws.resample(*table[k]) for k in tags]))
        print(name,stats[name]['recall'],flush=True)
    return stats,raw,boot,pred,by_source,sizes


def contrasts(panel,stats,raw,boot,pred,src):
    out = {}
    for arm in 'DF':
        m,h,s = [arm+'+'+arm+'_'+v for v in 'MHS']
        base = arm+'_P6'
        pairs = [(m,base),(h,base),(s,base),(m,h),(m,s)]
        if arm=='D':
            pairs += [('D+F_M',base),(m,'D+F_M'),(m,'F+F_M'),('solo_D_M','solo_F_M')]
        for new,old in pairs:
            delta = raw[new]-raw[old]
            change = delta.mean(0)
            ds = src[new]-src[old]
            require(np.allclose(ds.mean(1),change[:,0]),'source macro')
            low = np.subtract(stats[new]['low'],stats[old]['low'])
            res = summary(change,boot[new]-boot[old])
            res.update(source=ds.tolist(), positive=(ds>1e-12).sum(1).tolist(), low=low.tolist(),
                       paired_counts=transitions(panel,pred[new],pred[old]), seed_recall=delta[:,:,0].tolist(),
                       leave_one_min=((ds.sum(1)-ds.max(1))/8).tolist())
            out[new+' vs '+old] = res
    for k in 'MHS':
        def diff(a):
            return a['D+D_'+k]-a['D_P6']-a['F+F_'+k]+a['F_P6']
        out['contrast_DminusF_'+k] = summary(diff(raw).mean(0),diff(boot))
    main = out['D+D_M vs D_P6']
    checks = dict(original=main['clean']['fixed'][0]>=-.01, compressed=main['crf32']['fixed'][0]>=.02,
        paired_bounds=min(main['crf32'][k][1] for k in ('fixed','recalibrated'))>0,
        equal=main['crf32']['equal'][0]>0, sources=main['positive'][1]>=5 and main['leave_one_min'][1]>0,
        fpr=max(stats['D+D_M']['fpr'])<=.055+1e-12 and max(main[v]['fpr'][0] for v in VIEWS)<=.005+1e-12,
        low=main['low'][0]<=1e-12, seeds=sum(x[1]>0 for x in main['seed_recall'])>=2)
    checks['replace'] = all(checks.values())
    checks['motion_controls'] = all(out['D+D_M vs D+D_'+k]['crf32']['recalibrated'][1]>0 for k in 'HS')
    return out,checks


def save_csv(pts,sizes):
    with Path('scores.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['model','view','cut','macro_recall','fpr','low_fpr','equal_recall','macro_auc','pika']+SOURCES)
        for name,report in pts.items():
            for v in VIEWS:
                z = report[v]
                w.writerow([name,v,report['cut'],z['recall'],z['fpr'],z['low'],z['equal'],z['auc'],z['pika'],
                            *(np.array(z['hits'])/sizes)])


def main(root,config,release,receipt):
    cfg = json.loads(config.read_bytes())
    spec = json.loads(release.read_bytes())
    panel = Panel(root)
    base = read(root,cfg,spec,receipt,panel)
    draws = Draws(panel,cfg['detector_rng'],cfg['draws'])
    stats,raw,boot,pred,src,sizes = endpoints(panel,cfg,*base,draws)
    effects,checks = contrasts(panel,stats,raw,boot,pred,src)
    save_csv(base[1],sizes)
    result = dict(commit=Path('commit.txt').read_text().strip(),script=sha(Path(__file__)),
                  inputs={p.name:sha(p) for p in (config,release,receipt,Path('bottleneck_review.py'),
                          Path('bottleneck_audit.py'))},scores=sha(Path('scores.csv')),sources=SOURCES,
                  n=sizes.tolist(),endpoints=stats,effects=effects,checks=checks)
    with Path('result.json').open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')
    print('complete',checks,sha(Path('result.json')),result['scores'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
