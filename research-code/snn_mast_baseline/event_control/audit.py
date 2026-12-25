"""Rebuild admitted keys independently of the B data writer; never open unselected media."""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from queue_control import DOC, ROOT, REPO, check, free, read, sha, version, write

DATA = ROOT / 'data'
SURVEY = DATA / 'survey'
CONTRACT = read(DOC.parent/'run.json')
DEV = 'development_test'


def lines(path):
    with path.open() as f:
        return [json.loads(row) for row in f]


def exhaustive(survey):
    rows=[r for r in survey if not r['reject']]
    data=[str(len(rows))]
    for r in rows:
        cells=[h for pair in r['phash'] for h in pair]
        check(len(cells)==10 and all(len(h)==16 for h in cells),'pHash input')
        data.append(' '.join(cells+[''.join(r['rgb_sha256'])]))
    with tempfile.TemporaryDirectory(dir=REPO.parent) as tmp:
        binary=Path(tmp)/'pairs'
        subprocess.run(['g++','-std=c++17','-O3','-march=native',Path(__file__).with_name('all_pairs.cpp'),
                        '-o',binary],check=True)
        out=subprocess.check_output([binary],input='\n'.join(data)+'\n',text=True)
    return {rows[int(i)]['sample_id'] for i in out.splitlines()},len(rows)*(len(rows)-1)//2


def admission():
    ready = read(SURVEY/'admission.ready.json')
    source = ROOT.parents[1] / CONTRACT['source']
    check(sha(source) == ready['manifest_sha256'] == CONTRACT['source_sha256'], 'manifest changed')
    raw = lines(source)
    check(len(raw)==38044,'manifest length')
    by_id={s['sample_id']:s for s in raw if s['real_source']!='msrvtt'}
    check(len(by_id)==28044,'source pool size')
    for file in ('cohort','admission','components'):
        check(sha((DATA if file=='cohort' else SURVEY)/(file+'.jsonl'))==ready[file+'_sha256'], file)
    cohort=lines(DATA/'cohort.jsonl')
    excluded={s['sample_id'] for s in lines(SURVEY/'components.jsonl')}
    survey=[]
    for part in ('pilot','full'):
        path=SURVEY/(part+'.jsonl')
        check(sha(path)==ready['survey_sha256'][part], 'survey hash')
        survey.extend(lines(path))
    check(len(survey)==len(by_id) and {r['sample_id'] for r in survey}==set(by_id),'incomplete survey')
    isolated,pairs=exhaustive(survey)
    check(isolated==excluded,('pair recheck mismatch',len(isolated-excluded),len(excluded-isolated)))
    lavie=defaultdict(list)
    for sid,doc in by_id.items():
        if doc['generator']=='Lavie':
            sample_number=int(Path(doc['path']).stem.rsplit('_',1)[1])
            lavie[sample_number%700].append(sid)
    check(len(lavie)==700 and all(len(group)==2 and set(group)<=excluded for group in lavie.values()),
          'unexpected rendition IDs')
    keep={min(group) for group in lavie.values()}
    excluded=excluded-keep
    check({s['sample_id'] for s in cohort if s['component_representative']}==keep,'representative rule')
    pools=defaultdict(list)
    accounting=defaultdict(Counter)
    selected={}
    for r in survey:
        s=by_id[r['sample_id']]
        check(s==raw[r['n3_index']] and s['expected_sha256']==r['expected_sha256'],'source binding')
        name=s['real_source'] or s['generator']
        check(name in {CONTRACT[k] for k in ('real','seen','mixed')} | set(CONTRACT['unseen']),'unknown source')
        check(s['label']==int(name!=CONTRACT['real']),'label')
        counter=accounting[name]
        counter['total']+=1
        if r['reject']:
            counter[r['reject']]+=1
            continue
        t=[Fraction(x) for x in r['pts']]
        check(len(t)==len(set(t))==len(set(r['ordinals']))==8 and sorted(t)==t and
              max(abs(x-t[0]-Fraction(k,8)) for k,x in enumerate(t))<=Fraction(1,16) and
              Fraction(r['span'])>=Fraction(7,8),'timing')
        if r['sample_id'] in excluded:
            counter['isolated']+=1
            continue
        pools[name].append(s)
        selected[r['sample_id']]=r
    expected={}
    for name,pool in pools.items():
        pool.sort(key=lambda s:hashlib.sha256(('evt1:'+s['ancestor_id']).encode()).digest())
        for i,s in enumerate(pool):
            if name==CONTRACT['real']:
                split='train' if i<6000 else 'calibration' if i<7000 else DEV if i<9000 else None
            elif name==CONTRACT['seen']:
                split='train' if i<6000 else DEV if i<7000 else None
            else:
                split=DEV
            accounting[name][split or 'unused']+=1
            if split:
                expected[s['sample_id']]=split
    check(len(cohort)==len(expected) and {s['sample_id']:s['split'] for s in cohort}==expected,'role assignment')
    for k in ('sample_id','ancestor_id','expected_sha256'):
        check(len({s[k] for s in cohort})==len(cohort), 'repeated '+k)
    for s in cohort:
        item=by_id[s['sample_id']]
        r=selected[s['sample_id']]
        check(all((item[k] or '')==(s[k] or '') for k in ('label','path','expected_sha256','ancestor_id',
                                                          'generator','real_source')), 'source/role mismatch')
        check(s['rgb_sha256']==r['rgb_sha256'] and s['native_pts']==r['pts'] and s['ordinals']==r['ordinals'],
              'wrong decoded frame references')
        if len(set(s['rgb_sha256']))<8:
            accounting[s['real_source'] or s['generator']]['selected_repeated_rgb']+=1
    check(all(accounting[n][DEV]>0 for n in CONTRACT['unseen']), 'missing generator')
    sizes=Counter(expected.values())
    check(sizes['train']==12000 and sizes['calibration']==1000 and
          accounting[CONTRACT['real']][DEV]==2000 and accounting[CONTRACT['seen']][DEV]==1000,'bad sizes')
    return dict(verified=True,source_sha256=sha(source),cohort_sha256=sha(DATA/'cohort.jsonl'),
                survey_commit=ready['commit'],review_commit=version()['commit'],n=len(cohort),
                pairs=pairs,isolated=len(excluded),representatives=len(keep),sizes=sizes,
                paired_fps=ready['rendition_review']['representative_fps'],sources=dict(sorted(accounting.items())))


if __name__=='__main__':
    free(ROOT)
    result=admission()
    write(REPO.parent/'admission_review.json',result)
    print(json.dumps(result,sort_keys=True))
