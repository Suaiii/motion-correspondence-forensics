"""Concise manuscript cross-checks from the signed A-R7 tables. All contrasts are left minus right."""
import json
from statistics import mean
from ar7_closeout import ARMS, SOURCES, SEEDS, DATA, index, load, main as verify, read, require


def summarize():
    verify()
    guards=load('guards')
    steps=load('steps')
    scores=index('scores','seed source arm group method')
    layers=load('layers')
    effects=index('contrasts','panel contrast source arm metric')
    absolute=index('levels','panel contrast source arm metric')
    ancestors=index('ancestors','panel contrast source arm alpha role')
    result={}
    def pair(arm,contrast,role='equal5|held',d='macro',panel='989'):
        row=effects[panel,contrast,d,arm,role]
        return [round(100*float(row[k]),6) for k in ('point','lo','hi')]
    def avg(rows,key):
        return mean(float(row[key]) for row in rows)
    for arm in ARMS:
        obj = result[arm] = {}
        for mode in ('N','Nlate','F'):
            valid=[r for r in guards if r['arm']==arm and r['method']==mode and
                   r['group'] in ('cal','989-real','989-held')]
            require(len(valid)==18,'validity table')
            out=obj[mode]={}
            out['failures']=['-'.join((r['seed'],r['source'],r['group'])) for r in valid
                             if '0' in [r['dose_ok'],r['range_ok']]]
            ratios=[float(r[k+'_ratio']) for r in valid for k in ('mean','max','sd')]
            out['rms_ratios']=[min(ratios),max(ratios)]
            out['max_saturation_change_pp']=max(abs(float(r[k+'_pp'])) for r in valid for k in ('low','high'))
            out['min_clip_fraction']=min(float(r['changed_fraction']) for r in valid)
            out['floors']=sum(int(r[k+s]) for r in valid for k in ('mean','max','sd') for s in ('_floor','_floor0'))
            for group in ('cal','989-real','989-seen','989-held'):
                use=[r for r in guards if r['group']==group and r['arm']==arm and r['method']==mode]
                items=[r for r in steps if r['group']==group and r['arm']==arm and r['method']==mode and r['target']=='1']
                part=[scores[s,d,arm,group,mode] for s in SEEDS for d in SOURCES]
                before=[scores[s,d,arm,group,'T0'] for s in SEEDS for d in SOURCES]
                z=out[group]={k:avg(use,k) for k in ('changed_fraction','element_fraction','history_mad','activation_mad',
                                        'low_t0','low','high_t0','high','mean_s0','mean_s','max_s0','max_s','sd_s0','sd_s')}
                z.update({k:avg(part,k) for k in ('mean','sd','abs_delta','delta')})
                z.update({k:sum(int(r[k]) for r in part) for k in ('changed_stats','changed_projection','changed_logit','changed5','changed1')})
                z.update({k+'_t0':avg(before,k) for k in ('mean','sd')})
                z.update({k:sum(int(r[k]) for r in items)/sum(int(r['elements']) for r in items) for k in ('increased','decreased')})
                z['layers']={}
                for row in layers:
                    if row['arm']==arm and row['group']==group and row['method']==mode:
                        bucket=z['layers'].setdefault(row['layer'],[0,0,0,0])
                        for i,key in enumerate(('clip_steps','changed','appeared','vanished')):
                            bucket[i]+=int(row[key])
        obj['conditions']={}
        for mode in ('T0','N','Nlate','F'):
            per=obj['conditions'][mode]={}
            for k in ('ema','position','mean'):
                per[k+'_gap']=mean(float(scores[s,d,arm,'989-held',mode][k])-float(scores[s,d,arm,'989-real',mode][k])
                                  for s in SEEDS for d in SOURCES)
            per.update({k:float(absolute['989',mode,'macro',arm,k]['point'])*100 for k in
                        ('0.05|fixed|fpr','0.05|fixed|held','0.05|fixed|seen','equal5|held','auroc|held')})
        obj['exchanges']={}
        for d in ('H','W','both'):
            for role in ('fpr','seen','held'):
                x=ancestors['989','T0-N',d,arm,'0.05',role]
                obj['exchanges'][d+'-'+role]=[int(x[k]) for k in ('gain','loss','unique_gain','unique_loss','both_signs','unique_changed')]
    for arm in (*ARMS,'excess'):
        obj=result.setdefault(arm,{})
        obj['paired']={name:{d:pair(arm,name,d=d) for d in (*SOURCES,'macro')}
                       for name in ('T0-N','F-Nlate','T0-Nlate','T0-F')}
        obj['matched_993']=pair(arm,'T0-N',panel='993')
        obj['secondary']={k:pair(arm,'T0-N',k) for k in ('0.05|fixed|fpr','0.05|fixed|seen','0.05|fixed|held',
                          '0.05|recalibrated|held','0.01|fixed|fpr','0.01|fixed|held','auroc|held')}
        obj['seeds']={}
        for d in (*SOURCES,'macro'):
            x=effects['989','T0-N',d,arm,'equal5|held']
            obj['seeds'][d]={k:[float(x[k+q])*100 for q in ('','_lo','_hi')] for s in SEEDS for k in ('s'+s,'omit'+s)}
    result['screen']=read(DATA/'receipt.json')['stats']['screen']
    return result


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2,allow_nan=False))
