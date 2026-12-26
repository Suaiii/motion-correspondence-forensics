"""Build compact review tables from frozen JSON. No cloud credentials or scores needed."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

DOC = Path(__file__).resolve().parents[3]/'research/records/2026-12-26-snn-event-match'
HELD = ('Crafter','Gen2','HotShot','Lavie','ModelScope','MoonValley','MorphStudio','Show_1','Sora')
VIEWS = ('clean','crf32')
TOP = 'D_trace_rare'
FIELDS = ('recall','fpr','low','other','eq','auc','recall1','fpr1','seen','mixed','no_sora')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def near(a,b):
    require(math.isclose(a,b,abs_tol=1e-12,rel_tol=0),f'{a} vs {b}')


def load(rel):
    path = DOC/(rel+'.json')
    return json.loads(path.read_bytes())


def emit(filename,rows):
    with (DOC/filename).open('w',newline='',encoding='utf-8') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def sealed(folder):
    receipt = load(folder+'/receipt')
    require(receipt['verified'],folder)
    checked = 0
    for key,expected in receipt.get('files',receipt).items():
        p = DOC/folder/(key+'.json')
        if p.exists() and isinstance(expected,str) and len(expected)==64:
            require(hashlib.sha256(p.read_bytes()).hexdigest()==expected,str(p))
            checked += 1
    require(checked>0,'empty receipt: '+folder)
    return checked


def pct(x):
    return f'{100*x:.5f}'


def deep_endpoints():
    cfg = load('run')
    plan,receipt = cfg['train'],load('deep/receipt')
    training = load('deep/training')
    means = load('deep/averages')
    seeds = {s:load('deep/seed'+str(s)) for s in cfg['seeds']}
    arms = plan['cells']+plan['control']
    require(set(arms)==set(means) and len(training)==len(arms)*len(seeds),'endpoint count')
    for arm in arms:
        by_seed = []
        for s,results in seeds.items():
            key = f'{s}-{arm}'
            detail = training[key]
            require(detail['steps']==plan['steps'] and
                    set(detail['scores'])==set(plan['views']),'training or prediction incomplete')
            if arm in plan['cells']:
                require(detail['commit']==receipt['queue']['commit'],'wrong endpoint')
            by_seed.append(results[key])
        for v in means[arm]:
            for metric in FIELDS:
                near(means[arm][v][metric],mean(row[v][metric] for row in by_seed))
            if v in VIEWS:
                for row in by_seed:
                    population(row[v])


def population(row):
    src = row['source']
    for key in ('kinetics400','pika',*HELD,'WildScrape'):
        a = src[key]
        near(a['hits']/a['n'],a['rate'])
        near(a['hits1']/a['n'],a['rate1'])
    for metric,attr in [('recall','rate'),('recall1','rate1'),('eq','equal'),('auc','auc')]:
        near(row[metric],mean(src[k][attr] for k in HELD))
    for field in ['low','other']:
        near(row[field],row[field+'_fp']/row[field+'_n'])
    near(row['low_fp']+row['other_fp'],src['kinetics400']['hits'])
    near(row['fpr'],src['kinetics400']['rate'])
    near(row['fpr1'],src['kinetics400']['rate1'])
    require(src['kinetics400']['n']==2000 and row['low_n']==200 and
            sum(src[k]['n'] for k in HELD)==6876,'denominator')


def sources():
    temporal = load('balance1/summary')[TOP]
    joint = load('balance1/fused')
    sem,mix = joint['semantic'],joint[TOP]
    overlap = load('robust1/errors')
    intervals = load('robust1/fusion')[TOP+'-semantic']
    rows = []
    for v in VIEWS:
        for key in [*HELD,'kinetics400','pika','WildScrape']:
            entries = [r[v]['source'][key] for r in [temporal,sem,mix]]
            a,s,f = entries
            err = overlap[v]['mix_'+TOP+'-semantic'][key]
            require(a['n']==s['n']==f['n'],'source count')
            require(err['n']==(668 if key=='WildScrape' else a['n']),'overlap count')
            require(err['n']==sum(err[k] for k in ['both','neither','candidate_only','other_only']),
                    'error table')
            if err['n']==f['n']:
                require(err['candidate_only']+err['both']==f['hits'] and
                        err['other_only']+err['both']==s['hits'],'paired count')
            if key in HELD:
                near(f['rate']-s['rate'],intervals[v]['recall']['source'][key])
            rows.append(dict(view=v,source=key,role='unseen' if key in HELD else
                {'kinetics400':'real','pika':'seen','WildScrape':'mixed'}[key],
                n=f['n'],temporal_flags=a['hits'],semantic_flags=s['hits'],fusion_flags=f['hits'],
                temporal_pct=pct(a['rate']),semantic_pct=pct(s['rate']),fusion_pct=pct(f['rate']),
                fusion_minus_semantic_pp=pct(f['rate']-s['rate']),matched_n=err['n'],
                both_flag=err['both'],fusion_only=err['candidate_only'],semantic_only=err['other_only'],
                neither=err['neither'],temporal_1pct_flags=a['hits1'],semantic_1pct_flags=s['hits1'],
                fusion_1pct_flags=f['hits1']))
        for k in HELD:
            scores = intervals[v]['recall']
            near(scores['without_source'][k],mean(x for a,x in scores['source'].items() if a!=k))
    emit('sources.csv',rows)


def operating():
    out = []
    def add(family,path,keys=None,seeds=1,part=None):
        data = load(path)
        if part:
            data = data[part]
        for key in keys or data:
            for v in VIEWS:
                r = data[key][v]
                if isinstance(r['source'][HELD[0]],dict):
                    population(r)
                else:
                    near(r['recall'],mean(r['source'][k] for k in HELD))
                    near(r['fpr'],r['source']['kinetics400'])
                repeats = 1 if (family,key)==('retrained','K') else seeds
                out.append(dict(series=family,model=key,view=v,model_count=repeats,
                                **{m+'_pct':pct(r[m]) for m in FIELDS},source_json=path+'.json'))
    add('original','pair1/averages',['SD','SF','tapSD','tapSF'],3)
    add('original','pair1/averages',['statistics','semantic','D_count','F_count','Z_count'])
    add('original_fusion','fusion1/averages',['SD'],3)
    add('precision','factor1/summary')
    add('alignment','align1/summary')
    add('transmission','predict1/summary')
    add('cost','balance1/summary')
    add('fusion','balance1/fused')
    add('retrained','learn1/averages',seeds=3,part='refit')
    add('joint','learn1/averages',seeds=3,part='joint')
    add('relay','relay1/averages',['DD','DF','FF','DZ','FD','SS'],3)
    add('coincidence','coincidence1/summary')
    add('depth','deep/averages',['ND','NF','QD','QF','OD','AN'],3)
    emit('operating_points.csv',out)


def effects():
    rows = []
    inputs = {
        'factor1/estimates':['D17_count-rate','D17_trace-count','D17-D5_trace','D5-Z5_trace',
                             'D17-Z17_trace','carry_by_precision_trace','D17-F_trace'],
        'align1/estimates':['D17_RPX-'+k for k in ['RP','RX','PX','block','shift','replay']]+
                           ['F_RPX-shift','interaction_shift'],
        'robust1/temporal':[TOP+'-'+k for k in ['D_count_uniform','D_trace_uniform',
                                                'D_count_rare','F_trace_rare','Z_trace_rare']],
        'robust1/fusion':[TOP+'-'+k for k in ['semantic','D_count_uniform','F_trace_rare','Z_trace_rare']],
        'predict1/estimates':['P9-'+k for k in ['E','A9','S9','F','Z9']],
        'learn1/estimates':['D-K','D-F','D-Z'],
        'deep/estimates':['ND-SD','QD-SD','QD-ND','ND-NF','QD-QF','reset_interaction'],
    }
    for rank in [1,5]:
        inputs['coincidence1/estimates'+str(rank)] = [
            'D_cross-base','D_cross-shift','D_cross-F_cross','D_cross-Z_cross',
            'D_cross-lift-F','D_cross-lift-Z','mix_D_cross-base','mix_D_cross-semantic']
    for path,tags in inputs.items():
        table = load(path)
        if path=='learn1/estimates':
            table = table['refit']
        for tag in tags:
            for metric in ['recall','fpr']:
                effects = [table[tag][view][metric] for view in (*VIEWS,'crf32_minus_clean')]
                near(effects[2]['point'],effects[1]['point']-effects[0]['point'])
                for label,cell in zip((*VIEWS,'crf32_minus_clean'),effects):
                    nums = [cell['point'],*cell['frozen'],*cell['recalibrated']]
                    require(all(math.isfinite(x) for x in nums) and nums[1]<=nums[2]
                            and nums[3]<=nums[4],'CI bounds')
                    if metric=='recall':
                        near(cell['point'],mean(cell['source'].values()))
                    fields = ['point_pp','fixed_lo_pp','fixed_hi_pp','recal_lo_pp','recal_hi_pp']
                    rows.append(dict(source_json=path+'.json',contrast=tag,metric=metric,view=label,
                        calibration_target_pct=1 if path.endswith('estimates1') else 5,
                        **dict(zip(fields,map(pct,nums)))))
    emit('paired_effects.csv',rows)


def report():
    n = sum(sealed(folder) for folder in ('bank1','bank2','bank3','bank4','change1','polarity1',
            'tap1','fusion1','stress1','trace1','balance1','align1','predict1','robust1','factor1',
            'learn1','pair1','relay1','deep','coincidence1','recheck1'))
    print('verified local summary hashes',n)
    deep_endpoints()
    operating()
    sources()
    effects()


if __name__=='__main__':
    report()
