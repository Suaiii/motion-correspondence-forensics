"""Rebuild the four small tables from the two signed analyses. No external dependencies."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
read = lambda file: json.loads((HERE/file).read_bytes())
digest = lambda file: sha256((HERE/file).read_bytes()).hexdigest()
SPEC = read('run.json')
SEEDS, ARMS, ORDER = map(SPEC.get,('seeds','arms','order'))
HELD = read('../2026-12-25-snn-event-coding/run.json')['unseen']
REAL = 'kinetics400'
MASKS = SPEC['b']['masks']


def inputs():
    audit = read('verification.json')
    assert audit['verified'] and audit['run']==SPEC['run'] and audit['config']==digest('run.json')
    assert audit['plan']==digest('PLAN.md') and audit['draws']==4000
    for k,h in audit['files'].items():
        assert digest(k+'.json')==h, k
    for file,protocol in [('a_receipt.json','a'),('b/receipt.json','b')]:
        r = read(file)
        assert r['verified'] and r['protocol']==digest(protocol+'/PROTOCOL.md')
        assert all(r[k]==audit[k] for k in ('plan','config','run'))
    tests = [t for e in read('a_receipt.json')['endpoints'].values()
             for block in ('checks','mixed_checks') for t in e[block].values()]
    assert len(tests)==54 and all(t['flips']==0 and t['n']==SPEC['n'] and
                                  t['max_abs']<SPEC['max_abs_exclusive'] for t in tests)
    cells,est = read('a_cells.json'),read('a_estimates.json')
    prior = read('../2026-12-26-snn-channel-swap/estimates.json')
    for arm in ARMS:
        for k,old in zip(('000','110','001','111'),('00','10','01','11')):
            for metric in ('recall','margin','real_margin','fpr'):
                assert abs(est[arm][metric][k]['point']-prior[arm][metric][old]['point'])<1e-12
    return cells,est,read('a_counts.json'),read('b/summary.json'),read('b/intervals.json')


def export(path,rows):
    with (HERE/path).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if type(v) is float else v for k,v in r.items()})
    print(path,len(rows))


def main():
    cells,est,counts,b,ci = inputs()
    summary, effects, probes, joint = [], [], [], []
    for arm in ARMS:
        group = [cells[f'{s}-{arm}'] for s in SEEDS]
        for j,k in enumerate(ORDER):
            row = {f:mean(c[f][j] for c in group) for f in ('recall','fpr','eq','auc','seen','mixed')}
            for f in ('recall','fpr'):
                assert abs(row[f]-est[arm][f][k]['point'])<1e-12
            for g in ('low','other'):
                row[g+'_fp'] = sum(c['groups'][g]['hits'][j] for c in group)
                row[g+'_n'] = sum(c['groups'][g]['n'] for c in group)
            summary.append(dict(arm=arm,swap=k,**row))
        for bg in ('0','1'):
            for metric in ('recall','margin'):
                delta = est[arm][metric]['x'+bg+'_diff']
                assert max(*delta['seed'],*delta['without_source'].values(),*delta['source'].values(),*delta['ci'])<0
            assert counts[arm][bg]['all']['R_both']>counts[arm][bg]['all']['D_both']
        full = counts[arm]['full']['all']
        assert full['R_in']>full['D_in'] and full['R_back']>full['D_back'] and full['R_both']>full['D_both']
    for arm,metrics in est.items():
        for metric,fields in metrics.items():
            for k,v in fields.items():
                drop = v.get('without_source',{}).values()
                effects.append(dict(arm=arm,metric=metric,effect=k,point=v['point'],lo=v['ci'][0],hi=v['ci'][1],
                                    seed_min=min(v['seed']),seed_max=max(v['seed']),
                                    drop_source_min=min(drop,default=''),drop_source_max=max(drop,default='')))
    for k in [*MASKS,'100-010','111-011','111-101','111-110']:
        for view in ('clean','crf32'):
            vals = ci[k][view]['recall']
            def values(mask):
                record = b[mask][view]
                by = record['source']
                return dict(**{f:record[f] for f in ('recall','fpr','eq','auc','within','seen','mixed')},
                            low_fpr=record['low_fp']/record['low_n'],other_fpr=record['other_fp']/record['other_n'],
                            probe_only_fake=sum(by[g]['probe_only'] for g in HELD),probe_only_fp=by[REAL]['probe_only'])
            metrics = values(k[:3])
            if '-' in k:
                base = values(k[-3:])
                metrics = {m:n-base[m] for m,n in metrics.items()}
            assert abs(metrics['recall']-vals['point'])<1e-12
            probes.append(dict(probe=k,view=view,**metrics,lo=vals['frozen'][0],hi=vals['frozen'][1],
                               recal_lo=vals['recalibrated'][0],recal_hi=vals['recalibrated'][1]))
    bridge = read('bridge.json')
    union = read('bridge_union.json')
    for arm in ARMS:
        for g,blocks in bridge[arm].items():
            for k,item in blocks.items():
                for m in MASKS:
                    r = union[arm][g][k]
                    out = dict(arm=arm,group=g,condition=k,mask=m,pairs=item['n'],videos=item['unique_video'])
                    for v in ('clean','crf'):
                        h = r['views'][v][m]
                        hist = h['video_seed_hist']
                        assert sum(int(i)*x for i,x in hist.items())==item[v][m]==h['hit_pairs']
                        assert sum(hist.values())==h['any_seed_videos']<=item['unique_video']
                        out[v+'_positive_pairs'] = item[v][m]
                        out[v+'_positive_videos'] = h['any_seed_videos']
                    joint.append(out)
    export('a_summary.csv',summary)
    export('a_effects.csv',effects)
    export('b_probes.csv',probes)
    export('joint.csv',joint)


if __name__=='__main__':
    main()
