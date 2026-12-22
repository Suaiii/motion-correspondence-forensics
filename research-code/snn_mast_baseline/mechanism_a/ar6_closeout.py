"""Offline cross-check of the A-R6 public tables. Python standard library only."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REC = HERE.parents[2] / 'research/records/2026-12-04-snn-propagation/mechanism-a'
DATA = REC / 'ar6'
CONFIG = REC / 'AR6_CONFIG_20261222.json'
SOURCES = ('H','W')
SEEDS = ('101','103','107')
ARMS = ('i1d1','i1d0')
TARGETS = ('0.05','0.01')
ROLES = ('fpr','seen','held')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    with (DATA / (name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def index(name, columns):
    rows = load(name)
    result = {tuple(row[k] for k in columns.split()):row for row in rows}
    require(len(rows)==len(result),name+' duplicate rows')
    return result


def near(x,y):
    require(abs(float(x)-float(y))<=1e-12,f'numerical mismatch {x} {y}')


def authenticate(receipt):
    cfg = json.loads(CONFIG.read_text())
    meta = receipt['manifest']
    require(meta['commit']==meta['remote']=='ba110a59c777e023e2394aa3d7ffff40310341b4' and
            meta['release']==cfg['release'] and meta['config_sha256']==sha(CONFIG),'commit')
    require(receipt['status']=='complete' and receipt['exit_code']==0 and not receipt['training'],'completion')
    for key in ('cross','frozen'):
        independent = receipt['verify_'+key]
        require(independent['status']=='pass' and independent['comparisons']['max_error']<=1e-12
                and independent['screen']==receipt[key]['screen'],key+' verification')
        again = json.loads((DATA/'recheck-1'/(key+'.json')).read_text())
        require(set(again)==set(independent) and all(again[k]==v for k,v in independent.items()
                if k not in ('seconds','free_bytes')),key+' fresh replay')
    log = (DATA/'recheck-1/log').read_text().splitlines()
    require(log[0]==log[3] and log[1:3]==['cross 0','frozen 0'] and (DATA/'recheck-1/exit').read_text().strip()=='0',
            'independent exit code')
    for i,local in [(0,'receipt.json'),(4,'recheck-1/cross.json'),(5,'recheck-1/frozen.json')]:
        require(log[i].split()[0]==sha(DATA/local),'recheck hash '+local)
    tables = {k:v for stage in ('inputs','cross','frozen','layers') for k,v in receipt[stage]['exports'].items()}
    require(set(tables)=={p.stem for p in DATA.glob('*.csv')},'table inventory')
    for name,spec in tables.items():
        require(len(load(name))==spec['rows'] and sha(DATA/(name+'.csv'))==spec['sha256'],name+' integrity')
    require(receipt['conditions']==cfg['contract']['A']['conditions'],'conditions')
    for tag,m in receipt['models'].items():
        require(m['commit']==meta['commit'] and m['tag']==tag and m['status']=='pass' and m['unchanged']
                and m['clips']==3379 and m['bn_buffers']>0 and m['micro']==8 and m['zero_verified']>0,'freeze')
        require(m['checkpoint_sha256']==receipt['inputs']['models'][tag+'-D']['checkpoint_sha256'],'B4 D')
        for part in ('cal','dev'):
            replay = m['t0'][part]
            require(replay['flips']==replay['replay_cut_flips']==[0,0] and replay['max_abs']<=1e-5,'T0')
            require(all(m['checks'][part].values()) and m['checks'][part]['row_negatives']==4,part+' controls')
    calls = [v for k,history in receipt['logs'].items() for v in history if v['gpu']]
    require(len(calls)==len(receipt['models'])==12 and all(i['exit_code']==0 for i in calls),'GPU calls')
    for name,log in receipt['logs'].items():
        require(log[-1]['exit_code']==0 and log[-1]['gpu']==(name in receipt['models']),'job '+name)
    return len(tables),sum(v['rows'] for v in tables.values())


def verify_stage(stage):
    endpoints = index(stage+'_endpoints','panel seed source arm method')
    levels = index(stage+'_levels','panel contrast source arm metric')
    contrasts = index(stage+'_contrasts','panel contrast source arm metric')
    exchanges = index(stage+'_exchanges','panel seed source arm contrast alpha role tier')
    groups = index(stage+'_ancestors','panel contrast source arm alpha role')
    layers = index('layers_by_seed','seed source arm role contrast') if stage=='frozen' else None
    metrics = [k for k in next(iter(endpoints.values())) if '|' in k]
    comparisons = json.loads(CONFIG.read_text())['comparisons'] if layers else ['aligned-D']
    for (n,s,d,a,m),row in endpoints.items():
        anchor = 'T0' if layers else m
        require(row['anchor']==anchor and all(row[q]==endpoints[n,s,d,a,anchor][q] for q in ('cut5','cut1')),'cutoffs')
        for key in metrics:
            near(row[key],levels[n,m,d,a,key]['s'+s])
    for name in comparisons:
        left,right = name.split('-')
        for n,s,d,a in product(('989','993'),SEEDS,SOURCES,ARMS):
            l,r = (endpoints[n,s,d,a,m] for m in (left,right))
            for k in metrics:
                near(float(l[k])-float(r[k]),contrasts[n,name,d,a,k]['s'+s])
            for alpha,role in product(TARGETS,ROLES):
                key = (n,s,d,a,name,alpha,role)
                sections = [exchanges[key+(t,)] for t in ('zero','low','high')]
                total = exchanges[key+('all',)]
                for col in ('n','left','right','gain','loss','changed','repeat_p','repeated_clips'):
                    require(sum(int(row[col]) for row in sections)==int(total[col]),'strata '+col)
                require(int(total['n'])==int(n),'denominator')
                for cond,col in ((l,'left'),(r,'right')):
                    near(int(total[col])/int(n),cond[f'{alpha}|fixed|{role}'])
                if layers and n=='989':
                    trace = layers[s,d,a,role,name]
                    require(int(trace['logit'])==int(total['changed']),'logit coverage')
                    decision = 'decision5' if alpha=='0.05' else 'decision1'
                    require(int(trace[decision])==int(total['gain'])+int(total['loss']),'threshold crossings')
                    if name.startswith('aligned-'):
                        require(int(sections[0]['changed'])==0,'zero move')
    for (n,name,d,a,k),v in contrasts.items():
        x = [float(v['s'+s]) for s in SEEDS]
        near(mean(x),v['point'])
        for j,s in enumerate(SEEDS):
            near(mean(x[:j]+x[j+1:]),v['omit'+s])
            if a=='excess':
                near(x[j],float(contrasts[n,name,d,'i1d1',k]['s'+s])-float(contrasts[n,name,d,'i1d0',k]['s'+s]))
            if d=='macro':
                near(x[j],mean(float(contrasts[n,name,source,a,k]['s'+s]) for source in SOURCES))
    for (n,name,d,a,t,role),v in groups.items():
        selected = [exchanges[n,s,z,a,name,t,role,'all'] for s in SEEDS for z in (SOURCES if d=='both' else (d,))]
        for k in ('gain','loss'):
            require(sum(int(i[k]) for i in selected)==int(v[k]),'group counts')
            require(int(n)-int(v[k[0]+'_0'])==int(v['unique_'+k]),'unique ancestors')
        require(int(v['unique_gain'])+int(v['unique_loss'])-int(v['both_signs'])==int(v['unique_changed']), 'union')
    return dict(endpoints=len(endpoints),contrasts=len(contrasts),exchanges=len(exchanges),dedup=len(groups))


def main():
    receipt = json.loads((DATA/'receipt.json').read_text())
    count,rows = authenticate(receipt)
    checks = {s:verify_stage(s) for s in ('cross','frozen')}
    before = index('cross_endpoints','panel seed source arm method')
    fresh = index('frozen_endpoints','panel seed source arm method')
    reference = json.loads((REC.parent / 'joint-ab/ar5-b9/B4_D_REFERENCE.json').read_text())
    fields = dict(fpr='0.05|fixed|fpr', seen='0.05|fixed|seen', held='0.05|fixed|held',
                  held_auroc='auroc|held', held_equal_fpr='equal5|held')
    archive_checks = 0
    for (n,s,d,a,m),row in before.items():
        if m=='D':
            target = reference['panels'][n]['cells']['-'.join((s,d,a,m))]
            for k,metric in fields.items():
                near(row[metric],target[k])
                archive_checks += 1
            for key in row:
                if '|fixed|' in key:
                    near(row[key],fresh[n,s,d,a,'T0'][key])
    require(archive_checks==120, 'B4 reference coverage')
    layer = index('layers','source arm role contrast stage')
    detail = index('layers_by_seed','seed source arm role contrast')
    for (d,a,role,name,stage),row in layer.items():
        require(int(row['changed'])==sum(int(detail[s,d,a,role,name][stage]) for s in SEEDS),'layer '+stage)
    return dict(status='pass',tables=count,rows=rows,D_reference_checks=archive_checks,layer_checks=len(layer),**checks)


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
