"""Rebuild the compact tables using only the signed aggregate results."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/'2026-12-25-snn-event-coding'
read = lambda file: json.loads(file.read_bytes())
digest = lambda file: sha256(file.read_bytes()).hexdigest()
SPEC = read(HERE/'run.json')
SEEDS, ARMS, KEYS = map(SPEC.get,('seeds','arms','order'))
HELD = read(PARENT/'run.json')['unseen']
REAL = 'kinetics400'


def inputs():
    audit = read(HERE/'verification.json')
    assert audit['verified'] and audit['config']==digest(HERE/'run.json') and audit['plan']==digest(HERE/'PLAN.md')
    for k in ('cells','estimates','receipt','statistics'):
        assert audit['files'][k]==digest(HERE/(k+'.json'))
    release = read(HERE/'receipt.json')
    assert release['verified'] and release['config']==audit['config'] and release['plan']==audit['plan']
    assert release['parents']==SPEC['parents'] and not release['training'] and not release['refit']
    checks = [t for e in release['endpoints'].values() for group in ('checks','mixed_checks') for t in e[group].values()]
    assert len(checks)==36 and all(t['n']==SPEC['n'] and t['flips']==0 and
                                  t['max_abs']<SPEC['max_abs_exclusive'] for t in checks)
    cells = read(HERE/'cells.json')
    estimates = read(HERE/'estimates.json')
    with (PARENT/'control/masks.csv').open() as f:
        for row in csv.DictReader(f):
            a = row['arm']
            if row['mask']!='empty' or a not in ARMS or row['view'] not in ('clean','crf32'):
                continue
            k = '00' if row['view']=='clean' else '11'
            for m in ['fpr','recall']:
                assert abs(float(row[m])-estimates[a][m][k]['point'])<1e-8
            for g in HELD:
                assert abs(float(row[g])-estimates[a]['recall'][k]['source'][g])<1e-8
    return cells,estimates


def export(path, rows):
    with (HERE/path).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()})


def details(cells,estimates):
    rows = []
    for key,cell in cells.items():
        seed,arm = key.split('-')
        for g,values in cell['groups'].items():
            for i,k in enumerate(KEYS):
                row = {field:x[i] if isinstance(x,list) else x for field,x in values.items()}
                assert row['n']==sum(row[h] for h in ('both_correct','both_wrong','added_error','corrected'))
                rows.append(dict(seed=seed,arm=arm,source=g,view=k,**row))
    export('source_counts.csv',rows)
    rows = []
    for arm, metrics in estimates.items():
        for m,table in metrics.items():
            for k,entry in table.items():
                omitted = list(entry.get('without_source',{}).values())
                rows.append(dict(arm=arm,metric=m,contrast=k,point=entry['point'],lo=entry['ci'][0],
                                 hi=entry['ci'][1],**{f'seed{s}':v for s,v in zip(SEEDS,entry['seed'])},
                                 min_drop_source=min(omitted,default=''),max_drop_source=max(omitted,default=''),
                                 no_sora=entry.get('without_source',{}).get('Sora','')))
    export('effects.csv',rows)


def overview(cells,estimates):
    rows = []
    for arm in ARMS:
        arms = [cells[f'{s}-{arm}'] for s in SEEDS]
        for i,k in enumerate(KEYS):
            a = estimates[arm]
            result = {m:table[k]['point'] for m,table in a.items()}
            group = lambda g:[c['groups'][g] for c in arms]
            count = lambda g,m:sum(r[m][i] for r in group(g))
            rate = lambda g,m:mean(r[m][i]/r['n'] for r in group(g))
            held = lambda m:mean(rate(g,m) for g in HELD)
            delta = held('corrected')-held('added_error')
            assert abs(result['recall']-a['recall']['00']['point']-delta)<1e-12
            assert abs(result['fpr']-rate(REAL,'hits'))<1e-12
            assert count(REAL,'hits')==count('low','hits')+count('other','hits')
            weakest = min(HELD,key=lambda g:rate(g,'hits'))
            rows.append(dict(arm=arm,view=k,**result,auc=mean(c['auc'][g][i] for c in arms for g in HELD),
                             seen=rate('pika','hits'),mixed=rate('WildScrape','hits'),
                             without_sora=a['recall'][k]['without_source']['Sora'],
                             weakest=weakest,weakest_rate=rate(weakest,'hits'),
                             new_miss=held('added_error'),fixed_miss=held('corrected'),
                             kept_hit=held('both_correct'),kept_miss=held('both_wrong'),
                             false_pos=count(REAL,'hits'),new_fp=count(REAL,'added_error'),
                             corrected_fp=count(REAL,'corrected'),low_fp=count('low','hits'),
                             other_fp=count('other','hits'),low_margin=mean(r['margin'][i] for r in group('low')),
                             other_margin=mean(r['margin'][i] for r in group('other'))))
    export('summary.csv',rows)
    for row in rows:
        print(row['arm'],row['view'],*[round(row[k],5) for k in ('recall','fpr','margin','real_margin','tail','auc')],
              row['low_fp'],row['other_fp'])


def overlap(cells):
    report = read(HERE/'overlap.json')
    assert report['primary']==digest(HERE/'verification.json') and report['order']==KEYS[1:]
    rows = report['cells']
    units = [f'{s}/{g}' for s in SEEDS for g in HELD]
    for arm in ARMS:
        for key in units:
            s,g = key.split('/')
            rec = rows[key][arm]
            counts = cells[f'{s}-{arm}']['groups'][g]
            assert [rec['initial'],rec['lost']]==[counts['hits'][0],counts['added_error'][3]]
            assert rec['lost']==rec['lost_and_pixel']+rec['lost_and_trajectory']-rec['lost_and_both']+rec['only_joint']
        print(arm,{k:sum(rows[u][arm][k] for u in units) for k in rows[units[0]][arm]})
    for arm in ('SD-OD','SD-SF'):
        paired = [rows[u][arm] for u in units]
        for j,k in enumerate(KEYS[1:]):
            totals = {q:sum(r[q][j] for r in paired) for q in ('left','right','both','neither')}
            assert sum(totals.values())==sum(r['common'] for r in paired)
            print(arm,k,sum(totals.values()),totals)


if __name__=='__main__':
    cells, estimates = inputs()
    details(cells,estimates)
    overview(cells,estimates)
    overlap(cells)
