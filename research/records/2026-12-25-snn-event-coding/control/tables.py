"""Render compact, reproducible tables from the sealed control summaries only."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT.parent/'run.json').read_bytes())
HELD=CONFIG['unseen']
SEEDS=CONFIG['seeds']
ARMS=CONFIG['primary']+CONFIG['full_continuous']+CONFIG['dense_reference']


def load(key):
    obj=json.loads((ROOT/(key+'.json')).read_bytes())
    assert len(obj['cloud_sha256'])==64 and obj['relative_path']
    return obj['summary']


def verify(name,key):
    f=json.loads((ROOT/(name+'.json')).read_bytes())
    assert f['cloud_sha256']==key, name
    return f['summary']


def csv_out(name,records):
    records=list(records)
    assert len(records)>0
    path=ROOT/(name+'.csv')
    with path.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        for row in records:
            writer.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()})
    print(path.name,len(records))


def headline(stage):
    receipt=load(stage+'_receipt')
    means=verify(stage+'_means',receipt['files']['means'])
    refs=verify('references_references',load('references_receipt')['files']['references'])
    for view in means:
        for arm in ('semantic','statistics',*receipt['arms']):
            for kind in (['raw','fusion'] if arm in ARMS else ['raw']):
                rec=means[view][arm][kind] if arm in ARMS else refs[view][arm]
                groups={g:rec['source'][g] if arm in ARMS else rec['source'][g]['rate'] for g in HELD}
                assert abs(statistics.mean(groups.values())-rec['recall'])<1e-10
                assert abs(statistics.mean(z for k,z in groups.items() if k!='Sora')-rec['no_sora'])<1e-10
                fields=['fpr','recall','eq','auc','no_sora','ten','seen','mixed','recall1','fpr1']
                yield dict(view=view,arm=arm,score=kind,**{k:rec[k] for k in fields},
                           low_group=min(groups,key=groups.get),low_recall=min(groups.values()),**groups)


def intervals():
    receipt=load('score_receipt')
    for kind in ('raw','fusion'):
        table=verify('score_'+kind,receipt['files'][kind])
        for k,views in table.items():
            for panel,metrics in views.items():
                for label,t in metrics.items():
                    assert abs(statistics.mean(t['seed'])-t['point'])<1e-10
                    row=dict(score=kind,comparison=k,view=panel,metric=label,point=t['point'],
                             fixed_low=t['frozen'][0],fixed_high=t['frozen'][1],
                             recal_low=t['recalibrated'][0],recal_high=t['recalibrated'][1],
                             **{'seed_'+str(s):v for s,v in zip(SEEDS,t['seed'])},
                             **{'without_'+str(s):v for s,v in zip(SEEDS,t['without_seed'])})
                    if label=='recall':
                        assert abs(statistics.mean(t['source'].values())-t['point'])<1e-10
                        assert abs(statistics.mean(t['without_source'].values())-t['point'])<1e-10
                    row.update({g:t.get('source',{}).get(g) for g in HELD})
                    row.update({'without_'+g:t.get('without_source',{}).get(g) for g in HELD})
                    yield row


def rescues():
    receipt=load('repair_receipt')
    stats=verify('repair_summary',receipt['summary'])
    for arm in ARMS:
        for kind in ('raw','fusion'):
            for part in ('nine','real'):
                pop=receipt['semantic_partitions'][part]
                for s in SEEDS:
                    record=stats[f'{arm}/{kind}/{s}'][part]
                    assert record['net_correct']==record['recovered']-record['wrong_on_semantic_success']
                    yield dict(arm=arm,score=kind,seed=s,group=part,n=sum(pop.values()),
                               n_semantic_new_errors=pop['lost'],n_semantic_both_wrong=pop['missed'],**record)


def transfers():
    receipt=load('exfull_receipt')
    stats=verify('exfull_summary',receipt['files']['summary'])
    for k,views in sorted(stats.items()):
        for v,t in views.items():
            assert abs(t['before']-t['lost']+t['corrected']-t['after'])<1e-10
            yield dict(model=k,panel=v,**t)


def masks():
    receipt=load('masks_receipt')
    stats=verify('masks_summary',receipt['files']['summary'])
    strata=verify('mask_groups_summary',load('mask_groups_receipt')['summary'])
    real=CONFIG['real']
    for view in CONFIG['views']:
        for arm in ARMS:
            model=stats[view][arm]
            grouped=strata[arm+'/'+view]
            base=model['empty']
            assert sum(x['n'] for x in base['groups'].values())==receipt['views'][view]
            for g in (*HELD,real):
                for name in ('mean_motion','dark_border_gap'):
                    sizes = [grouped[name+side]['n'].get(g,0) for side in ('_at_or_below','_above')]
                    assert sum(sizes)==base['groups'][g]['n']
            for mask, item in model.items():
                groups=item['groups']
                def rate(g,field):
                    return statistics.mean(groups[g][field])/groups[g]['n']
                def macro(field):
                    return statistics.mean(rate(g,field) for g in HELD)
                assert abs(macro('hits')-item['recall'])<1e-12
                assert abs(macro('corrected')-macro('lost')-item['recall']+base['recall'])<1e-12
                assert abs(rate(real,'lost')-rate(real,'corrected')-item['fpr']+base['fpr'])<1e-12
                yield dict(view=view,arm=arm,mask=mask,real_n=groups[real]['n'],
                    held_n=sum(groups[g]['n'] for g in HELD),recall=item['recall'],fpr=item['fpr'],
                    recall_change=item['recall']-base['recall'],fpr_change=item['fpr']-base['fpr'],
                    added_miss=macro('lost'),corrected_miss=macro('corrected'),
                    added_fp=rate(real,'lost'),corrected_fp=rate(real,'corrected'),
                    **{g:rate(g,'hits') for g in HELD})


def run(stage):
    assert stage in ('first','clean','paired','full')
    if stage=='full':
        assert load('compare')['verified']
        csv_out('intervals',intervals())
        csv_out('rescues',rescues())
        csv_out('transfers',transfers())
        csv_out('masks',masks())
    csv_out(stage+'_metrics',headline(stage))


if __name__=='__main__':
    run(sys.argv[1])
