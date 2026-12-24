"""Validate the small, returned A-R7 evidence using the Python standard library only."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[2] / 'research/records/2026-12-04-snn-propagation/mechanism-a'
DATA = DOC / 'ar7'
CONFIG = DOC / 'AR7_CONFIG_20261223.json'
EXECUTION = 'f8d4f70d1e0be7bccd0e04389d7fa2a57ad5ac37'
RELEASE = '151cd322c7edc9abed5c95cf570160facaccfff6'
ARMS = ('i1d1','i1d0')
SOURCES = ('H','W')
SEEDS = ('101','103','107')
ROLES = ('fpr','seen','held')
MODES = ('T0','N','Nlate','F')
PANELS = ('989','993')
TARGETS = ('0.05','0.01')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def near(a,b,tol=1e-12):
    require(abs(float(a)-float(b))<=tol,f'{a} vs {b}')


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


def load(name):
    with (DATA/(name+'.csv')).open() as fp:
        return list(csv.DictReader(fp))


def index(name,keys):
    rows = load(name)
    out = {tuple(r[k] for k in keys.split()):r for r in rows}
    require(len(rows)==len(out),name+' unique keys')
    return out


def authenticate(r):
    cfg=read(CONFIG)
    meta=r['manifest']
    require(meta['commit']==meta['remote']==EXECUTION and meta['branch']=='snn/mechanism-a' and
            meta['release']==cfg['release']==RELEASE and meta['config_sha256']==sha(CONFIG) and
            meta['base']==cfg['contract']['A']['base'],'Git manifest and configuration')
    exit_info=read(DATA/'exit.json')
    require(r['status']==exit_info['status']=='complete' and r['exit_code']==exit_info['exit_code']==0 and
            not r['training'] and exit_info['receipt_sha256']==sha(DATA/'receipt.json'),'exit')
    require(tuple(r['conditions'])==MODES and r['inputs']['previous_receipt']==sha(DOC/'ar6/receipt.json')
            and not any(r['inputs']['overlap'].values()) and r['inputs']['row_negatives']==12,'inputs')
    require(r['inputs']['b4']['fixed_rate_matches']==72 and
            sum(z['ar6_chunks'] for z in r['inputs']['models'].values())==336,'B4 and A-R6')
    seals = {k:v for name in ('signal','head','stats') for k,v in r[name]['exports'].items()}
    require(set(seals)=={p.stem for p in DATA.glob('*.csv')} and len(seals)==10,'file inventory')
    for name,seal in seals.items():
        require(sha(DATA/(name+'.csv'))==seal['sha256'] and len(load(name))==seal['rows'],name+' export')
    v=r['verification']
    require(v['status']=='pass' and v['screen']==r['stats']['screen'] and v['comparisons']['max_error']<=1e-12
            and v['chunks']==336 and v['reconstructed_logits']==162192 and v['head_max']<=1e-5,'independent replay')
    require(v['signal_sha256']==r['signal_sha256']==r['stats']['signal_sha256']==r['head']['signal_sha256']
            and v['result_sha256']==r['stats_sha256'] and r['stats']['bootstrap']==cfg['contract']['A']['bootstrap'],
            'pre-scores seal and resampling')
    fresh = read(DATA/'recheck.json')
    seal = read(DATA/'recheck_seal.json')
    require(seal['exit_code']==0 and seal['before']==seal['after']==sha(DATA/'receipt.json') and
            seal['output']==sha(DATA/'recheck.json') and set(fresh)==set(v) and
            all(fresh[k]==v[k] for k in v if k!='seconds'),'read-only recheck')
    jobs = ['inputs']+['-'.join(t) for t in product(SEEDS,SOURCES,ARMS)]+['signal','head','stats','verify']
    require(set(r['logs'])==set(jobs) and set(r['models'])==set(jobs[1:13]),'worker inventory')
    last=0
    for name in jobs:
        z,=r['logs'][name]
        require(z['exit_code']==0 and z['gpu']==(name in r['models']) and z['start_unix']>=last,'order '+name)
        last=z['start_unix']
    for tag,m in r['models'].items():
        require(m['commit']==EXECUTION and m['tag']==tag and m['status']=='pass' and m['unchanged'] and
                m['clips']==3379 and m['micro']==8 and m['bn_buffers']>0 and m['chunks']==28 and
                m['checkpoint_sha256']==r['inputs']['models'][tag+'-D']['checkpoint_sha256'] and
                m['archive_sha256']==r['inputs']['models'][tag+'-D']['scores_sha256'],'frozen '+tag)
        for part,n in [('cal',400),('dev',2979)]:
            z=m['t0'][part]
            require(z['n']==n and z['flips']==z['replay_cut_flips']==[0,0] and z['max_abs']<=1e-5 and
                    m['checks'][part]['row_negatives']==4 and all(m['checks'][part].values()),part+' T0 and controls')
    return dict(tables=len(seals),rows=sum(v['rows'] for v in seals.values()),jobs=len(jobs))


def performance():
    end=index('endpoints','panel seed source arm method')
    levels=index('levels','panel contrast source arm metric')
    effects=index('contrasts','panel contrast source arm metric')
    exchange=index('exchanges','panel seed source arm contrast alpha role')
    ancestors=index('ancestors','panel contrast source arm alpha role')
    scores=index('scores','seed source arm group method')
    ref=read(DOC.parent/'joint-ab/ar5-b9/B4_D_REFERENCE.json')
    cols=dict(fpr='0.05|fixed|fpr',seen='0.05|fixed|seen',held='0.05|fixed|held',
              held_equal_fpr='equal5|held',held_auroc='auroc|held')
    comparisons=read(CONFIG)['comparisons']
    metrics=[k for k in next(iter(end.values())) if '|' in k]
    for n,s,d,a in product(PANELS,SEEDS,SOURCES,ARMS):
        anchor=end[n,s,d,a,'T0']
        for field,metric in cols.items():
            near(anchor[metric],ref['panels'][n]['cells']['-'.join((s,d,a,'D'))][field])
        for m in MODES:
            row=end[n,s,d,a,m]
            require(row['anchor']=='T0' and all(row[k]==anchor[k] for k in ('cut5','cut1')),'T0 cut')
            for k in metrics:
                near(row[k],levels[n,m,d,a,k]['s'+s])
        for name in comparisons:
            left,right=name.split('-')
            l,r=end[n,s,d,a,left],end[n,s,d,a,right]
            for k in metrics:
                near(float(l[k])-float(r[k]),effects[n,name,d,a,k]['s'+s])
            for alpha,role in product(TARGETS,ROLES):
                e=exchange[n,s,d,a,name,alpha,role]
                require(int(e['n'])==int(n) and int(e['net'])==int(e['left'])-int(e['right'])==
                        int(e['gain'])-int(e['loss']),'exchange nets')
                for side,values in (('left',l),('right',r)):
                    near(int(e[side])/int(n),values[alpha+'|fixed|'+role])
                for col in ('gain','loss'):
                    near(int(e[col])/int(n),effects[n,name,d,a,alpha+'|'+role+'|'+col]['s'+s])
                if left=='T0':
                    row=scores[s,d,a,n+'-'+('real' if role=='fpr' else role),right]
                    require(int(row['changed_logit'])==int(e['changed_score']) and
                        int(row['changed5' if alpha=='0.05' else 'changed1'])==int(e['gain'])+int(e['loss']),'flips')
                    near(float(row['delta']),-float(e['delta']))
    for dataset in (levels,effects):
        for (n,name,d,a,k),r in dataset.items():
            x = [float(r['s'+s]) for s in SEEDS]
            near(mean(x),r['point'])
            require(float(r['lo'])<=float(r['hi']),'percentiles')
            for j,s in enumerate(SEEDS):
                near(mean(x[:j]+x[j+1:]),r['omit'+s])
                if d=='macro':
                    near(x[j],mean(float(dataset[n,name,q,a,k]['s'+s]) for q in SOURCES))
                if a=='excess':
                    near(x[j],float(dataset[n,name,d,ARMS[0],k]['s'+s])-float(dataset[n,name,d,ARMS[1],k]['s'+s]))
    for (n,name,d,a,t,role),r in ancestors.items():
        entries=[exchange[n,s,q,a,name,t,role] for s in SEEDS for q in (SOURCES if d=='both' else (d,))]
        for k in ('gain','loss'):
            hist=[int(r[f'{k[0]}_{j}']) for j in range(7)]
            require(sum(hist)==int(n) and sum(j*v for j,v in enumerate(hist))==int(r[k])==
                    sum(int(e[k]) for e in entries) and int(r['unique_'+k])==int(n)-hist[0],'dedup counts')
        require(int(r['unique_gain'])+int(r['unique_loss'])-int(r['both_signs'])==int(r['unique_changed']),'union')
    return dict(endpoints=len(end),contrasts=len(effects),exchanges=len(exchange),ancestors=len(ancestors),old_points=120)


def signal_tables(r):
    keys='seed source arm group method'
    guards=index('guards',keys)
    steps=index('steps',keys+' t')
    layers=index('layers',keys+' layer')
    scores=index('scores',keys)
    readout=index('readout',keys+' t')
    width=27440
    for key,score in scores.items():
        base=key[:-1]+('T0',)
        entries=[readout[key+(str(t),)] for t in range(8)]
        for part in ('ema','position'):
            near(score[part],sum(float(z[part]) for z in entries))
        near(score['mean'],sum(float(score[k]) for k in ('ema','position','intercept')),1e-5)
        near(float(score['mean'])-float(scores[base]['mean']),score['delta'])
        for t in range(8):
            v=steps[key+(str(t),)]
            if int(v['target'])==0:
                require(all(int(v[k])==0 for k in ('increased','decreased','changed_clips')),'untouched step')
                for k in ('mean','max','sd','activation'):
                    near(v[k],steps[base+(str(t),)][k])
    tally={}
    for key,row in guards.items():
        s,d,arm,group,mode=key
        base=key[:-1]+('T0',)
        targets=range(3 if mode=='N' else 5,8)
        x,y=[[steps[k+(str(t),)] for t in targets] for k in (base,key)]
        n=int(row['n'])
        total=n*len(targets)
        require(int(row['targets'])==len(targets) and int(row['elements'])==width*total and
                int(row['changed_elements'])==sum(int(v['increased'])+int(v['decreased']) for v in y),'activation dose')
        near(int(row['changed_clips'])/n,row['changed_fraction'])
        near(int(row['changed_elements'])/(width*total),row['element_fraction'])
        dose=int(row['changed_clips'])*10>=n
        scale=True
        for k in ('low','high'):
            old,new=[sum(int(v[k]) for v in seq) for seq in (x,y)]
            near(old/total,row[k+'_t0'])
            near(new/total,row[k])
            near((new-old)*100/total,row[k+'_pp'])
            scale &= 20*abs(new-old)<=total
        for k in ('mean','max','sd'):
            old,new=[mean(float(v[k+'_between_sd'])**2 for v in seq)**.5 for seq in (x,y)]
            near(old,row[k+'_s0'])
            near(new,row[k+'_s'])
            ratio=max(new,1e-6)/max(old,1e-6)
            near(ratio,row[k+'_ratio'])
            scale &= .75<=ratio<=4/3
        require(int(row['dose_ok'])==dose and int(row['range_ok'])==scale,'signal guard')
        if group in ('cal','989-real','989-held'):
            tally.setdefault((arm,mode),[]).append((dose,scale))
        before=0
        for name in ('history','v','activation','fusion',*(f'block{i}' for i in range(1,9)),'gate_map','gate_stats'):
            level=layers[key+(name,)]
            require(int(level['clip_steps'])==total and int(level['changed'])==
                    before+int(level['appeared'])-int(level['vanished']),'layer transitions')
            before=int(level['changed'])
            if name in ('history','v','activation'):
                near(level['mad'],mean(float(v[name+'_mad']) for v in y))
                near(level['mad'],row[{'v':'voltage'}.get(name,name)+'_mad'])
    for (arm,mode),entries in tally.items():
        expected=r['signal']['validity'][arm][mode]
        require(len(entries)==18 and sum(v[0] for v in entries)==expected['dose'] and
                sum(v[1] for v in entries)==expected['scale'] and all(all(v) for v in entries)==expected['valid'],
                'all required groups')
    return dict(guards=len(guards),steps=len(steps),layers=len(layers),scores=len(scores),readout=len(readout))


def main():
    receipt=read(DATA/'receipt.json')
    return dict(status='pass',**authenticate(receipt),**performance(),**signal_tables(receipt))


if __name__=='__main__':
    print(json.dumps(main(),indent=2))
