"""Verify the mapping from actual decoded frames to training inputs; no prediction access."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'event_a'))
from common import DOC, ROOT, check, free, pin, read, sha, snapshot

DATA = ROOT/'data'
CONFIG = read(DOC.parent/'run.json')
COHORT = '74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f'
CLEAN = '138527c09555203cf9b53f893c313d4cec7b8c4ad6e081db236b214dc4386380'
DEV = 'development_test'


def records(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def name(row):
    return row['generator'] or row['real_source']


def load_material():
    free(ROOT)
    check(sha(DATA/'cohort.jsonl') == COHORT, 'cohort changed')
    check(sha(DATA/'clean.pt') == CLEAN == read(DATA/'clean.ready.json')['sha256'], 'clean changed')
    cohort = {x['sample_id']: x for x in records(DATA/'cohort.jsonl')}
    screen = read(DATA/'survey/admission.ready.json')
    survey = {}
    for part in ('pilot','full'):
        p = DATA/'survey'/(part+'.jsonl')
        check(sha(p) == screen['survey_sha256'][part], 'survey hash')
        for row in records(p):
            sid = row['sample_id']
            if sid in cohort:
                check(sid not in survey and not row['reject'], 'ineligible row')
                survey[sid] = row
    data = torch.load(DATA/'clean.pt', map_location='cpu', mmap=True, weights_only=True)
    check(len(cohort) == len(survey) == len(data['rows']) == 23557, 'incomplete rows')
    check(len({x['ancestor_id'] for x in data['rows']}) == len(cohort), 'repeated ancestor')
    combined = {}
    for i, x in enumerate(data['rows']):
        sid = x['sample_id']
        row, m = cohort[sid], survey[sid]
        check(sid not in combined and all(x[k] == row[k] for k in (
            'ancestor_id','expected_sha256','native_pts','split','label','generator','real_source')),
            'row mismatch')
        check(row['expected_sha256'] == m['expected_sha256'] and x['native_pts'] == m['pts'] and
              row['ordinals'] == m['ordinals'] and row['rgb_sha256'] == m['rgb_sha256'], 'frame mismatch')
        times = list(map(Fraction, x['native_pts']))
        check(len(times) == 8 and all(l < r for l,r in zip(times,times[1:])) and
              max(abs(t-times[0]-Fraction(k,8)) for k,t in enumerate(times)) <= Fraction(1,16), 'timestamps')
        check((len(set(m['rgb_sha256'])) < 8) == x['repeated_native'], 'RGB repeat flag')
        combined[sid] = dict(x, **{k:m[k] for k in ('fps','height','width','codec','pix_fmt')}, index=i)
    return combined, data


def describe(rows):
    groups = defaultdict(list)
    for x in rows.values():
        groups[x['split']+'/'+name(x)].append(x)
    output = {}
    for g, group in sorted(groups.items()):
        formats = Counter(f"{x['width']}x{x['height']}@{x['fps']}" for x in group)
        out = dict(n=len(group), n_formats=len(formats), most_common_format=formats.most_common(1)[0],
                   crf_odd=sum((x['width']%2 or x['height']%2) for x in group))
        for field in ('repeated_native','repeated_224','cut_proxy'):
            out[field] = sum(x[field] for x in group)
        for field in ('mean_motion','dark_border_gap'):
            out[field+'_q25_50_75'] = np.quantile([x[field] for x in group],[.25,.5,.75]).tolist()
        output[g] = out
    return output


def strata(rows):
    """Descriptive groupings fixed on original development rows; use the same IDs in every view."""
    groups = defaultdict(list)
    for sid, x in rows.items():
        if x['split'] == DEV:
            groups[name(x)].append(sid)
    for source, ids in sorted(groups.items()):
        for field in ('mean_motion','dark_border_gap'):
            med = np.median([rows[i][field] for i in ids])
            for high in (False,True):
                pick = [i for i in ids if (rows[i][field] > med) == high]
                if pick:
                    yield source, field+('_above' if high else '_at_or_below'), pick
        for flag in ('repeated_native','repeated_224','cut_proxy'):
            for active in (False, True):
                pick = [i for i in ids if rows[i][flag] == active]
                if pick:
                    yield source, flag+'_'+str(int(active)), pick
        if source == 'Lavie':
            for fps in ('8/1','24/1'):
                yield source, 'fps_'+fps, [i for i in ids if rows[i]['fps']==fps]


if __name__ == '__main__':
    torch.set_num_threads(1)
    version = snapshot()
    rows, _ = load_material()
    groups = describe(rows)
    result = dict(verified=True, cohort=COHORT, clean=CLEAN, code=version['commit'], n=len(rows),
                  by_split_source=groups, strata={k+'/'+b:len(ids) for k,b,ids in strata(rows)})
    folder = ROOT/'control'
    folder.mkdir(exist_ok=True)
    pin(folder/'material.json', result)
    print(json.dumps({k:[v[f] for f in ('n','crf_odd','repeated_native','repeated_224','cut_proxy')]
                      for k,v in groups.items()}, sort_keys=True))
