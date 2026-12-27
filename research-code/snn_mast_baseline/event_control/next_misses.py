"""Matched, descriptive error counts for the frozen 5% operating points (ERRORS.md)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from next_reference import check, load_scores


def paired(a, b):
    """Truth table of positive indicators, in view or model order."""
    return dict(n=len(a), both=int((a & b).sum()), first_only=int((a & ~b).sum()),
                second_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))


def counts(a, b, group, names, real):
    rows = {k: paired(a[group == k], b[group == k]) for k in [*names, real]}
    fake = group != real
    rows['pooled_fake'] = paired(a[fake], b[fake])
    return rows


def describe(rows, names):
    fake = rows['pooled_fake']
    rates = {key: sum(rows[k][key]/rows[k]['n'] for k in names)/len(names)
             for key in ('both', 'first_only', 'second_only', 'neither')}
    return dict(persistent_share_counts=fake['neither']/(fake['neither']+fake['first_only']),
                persistent_share_macro=rates['neither']/(rates['neither']+rates['first_only']),
                macro_cell_probabilities=rates, only_repair_new_upper_macro=1-rates['neither'],
                only_repair_new_upper_pooled=1-fake['neither']/fake['n'])


def stamped(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, path.name)
    return data


def joint(flags, group, names, real, path):
    previous = json.loads(stamped(path,'103498f4ac4c3b70f25ca81bb95178b1499e9947fa28f52b6a5b9223a84b98f0'))
    order = ['semantic','DI','FI','mix_DI','mix_FI']
    result = dict(protocol='2581732', bit_order=order, checked_pairs=0)
    for v in ('clean','crf32'):
        s,d,f,md,mf = [flags[k][v] for k in order]
        code = np.packbits(np.stack([s,d,f,md,mf]),axis=0)[0] >> 3
        rows = result[v] = {}
        for k in [*names,real,'pooled_fake']:
            mask = group!=real if k=='pooled_fake' else group==k
            rows[k] = {f'{i:05b}':int(n) for i,n in enumerate(np.bincount(code[mask],minlength=32))}
            if k=='pooled_fake':
                continue
            for a,b,key in [(md,s,'mix_D_trace_rare-semantic'),(mf,s,'mix_F_trace_rare-semantic'),
                            (md,mf,'mix_D_trace_rare-mix_F_trace_rare')]:
                cell = paired(a[mask],b[mask])
                cell['candidate_only'] = cell.pop('first_only')
                cell['other_only'] = cell.pop('second_only')
                check(cell==previous[v][key][k],'prior pair')
                result['checked_pairs'] += 1
    return result


def run(root, bundle, overlap=False):
    p = root/'snn_event_next_20261226_v1/p1'
    seal = '385ffc8e61df94fa7dcac88aff5c2a17c855733a36f889d98c4c1f7d2b1591a2'
    receipt = json.loads(stamped(p/'receipt.json', seal))
    summary = json.loads(stamped(p/'summary.json', receipt['files']['summary']))
    stamped(p/'scores.npz', receipt['files']['scores'])
    pkg = root/'snn_event_match_20261226_v1/inference/trace_v1.json'
    model = json.loads(stamped(pkg, '9ecb6b97331a4824a78b290d4c6c47c8c57b352e6329b44fcc65b9464a5f3894'))
    check(model['semantic'] == bundle['semantic'], 'semantic weights')
    by_id, data = load_scores(root, bundle)
    names, real = bundle['config']['sources'], bundle['config']['real']
    selected = {i: r['generator'] or r['real_source'] for i,r in by_id.items()
                if r['split'] == 'development_test' and (r['generator'] or r['real_source']) in [*names,real]}
    group = np.array(list(selected.values()))
    cal = [i for i,r in by_id.items() if r['split']=='calibration']
    check(len(cal)==1000 and all(by_id[i]['label']==0 for i in cal), 'calibration')
    check(len(selected)==8876 and (group==real).sum()==2000 and
          all(by_id[i]['label']==int(g!=real) for i,g in selected.items()), 'sample labels')
    x, deviations = {}, {}
    with np.load(p/'scores.npz', allow_pickle=False) as z:
        for view, key in [('clean','ids'), ('crf32','cids')]:
            ids, d, sem = data[view]
            first = {i:j for j,i in enumerate(ids)}
            second = {i:j for j,i in enumerate(z[key])}
            check(len(second)==len(z[key]) and first.keys()==second.keys(), 'view identity')
            target = [*selected, *cal] if view=='clean' else list(selected)
            ix, jx = [[index[i] for i in target] for index in [first, second]]
            x[view] = {name: z[name+'_'+view][jx] for name in ('DI','FI')}
            deviations[view] = float(np.max(np.abs(d[ix]-x[view]['DI'])))
            check(deviations[view]<1e-8, 'D anchor')
            x[view]['semantic'] = sem[ix]
    def standard(view, key):
        c = x['clean'][key][-len(cal):]
        return (x[view][key]-c.mean())/c.std()

    for view in x:
        x[view]['mix_DI'] = (standard(view,'DI')+standard(view,'semantic'))/2
    flags, cuts, totals, verified = {}, {}, {}, 0
    heads = [('DI','temporal'), ('FI',None), ('semantic','semantic'), ('mix_DI','fusion')]
    if overlap:
        for view in x:
            x[view]['mix_FI'] = (standard(view,'FI')+standard(view,'semantic'))/2
        heads.append(('mix_FI',None))
    for name, head in heads:
        rank = float(np.sort(x['clean'][name][-len(cal):])[-51])
        cuts[name] = model['cuts'][head][0] if head else rank
        check(abs(rank-cuts[name])<1e-8, 'old cut')
        flags[name] = {}
        for view in x:
            y = x[view][name]
            check(np.isfinite(y).all(), 'finite')
            b = flags[name][view] = y[:len(group)] > cuts[name]
            ref = summary[name][view]
            check(abs(ref['cuts'][0]-cuts[name])<1e-8, 'P1 cut')
            for k in [*names,real]:
                t = ref['source'][k]
                check((group==k).sum()==t['n'] and b[group==k].sum()==t['hits'], 'source counts')
                verified += 1
        cells = counts(flags[name]['clean'], flags[name]['crf32'], group, names, real)
        totals[name] = dict(cells=cells, **describe(cells, names))
    if overlap:
        result = joint(flags,group,names,real,pkg.parents[1]/'robust1/errors.json')
        return dict(result,p1_receipt=seal,verified_source_hits=verified,cuts=cuts)
    match = {v:counts(flags['DI'][v],flags['FI'][v],group,names,real) for v in x}
    for v in ('new_miss','persistent_miss'):
        changes = [(h['clean'] if v=='new_miss' else ~h['clean']) & ~h['crf32']
                   for h in (flags['DI'], flags['FI'])]
        match[v] = counts(*changes, group, names, real)
        del match[v][real]
    return dict(protocol='d2c9a94', p1_receipt=seal, verified_source_hits=verified,
                maximum_D_difference=deviations, cuts=cuts, clean_vs_crf32=totals, DI_vs_FI=match)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1]), json.load(sys.stdin), '--joint' in sys.argv),
                     indent=2, allow_nan=False))
