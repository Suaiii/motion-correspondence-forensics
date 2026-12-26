"""Reconcile two independent analyses, then count probe complements using sets."""
import numpy as np
from event_split import OUT, SPEC, ORDER, RECORD, version
from common import check, free, pin, read, sha
from paired import HELD, REAL, SEEDS
from material import DATA, COHORT, name, records


def reconcile(analysis,independent,counts):
    aliases = dict(gap0='x0_diff',gap1='x1_diff',interaction0='x0_interaction',interaction1='x1_interaction')
    errors = []
    integers = 0
    for arm,metrics in independent['points'].items():
        for metric,fields in metrics.items():
            for k,ref in fields.items():
                point = analysis[arm][metric][aliases.get(k,k)]
                errors.append(np.abs(np.subtract([ref['point'],*ref['ci']],[point['point'],*point['ci']])))
    for arm,fields in independent['counts'].items():
        for k,n in fields.items():
            check(counts[arm]['full']['all']['shared' if k=='both' else k]==n,'counts '+arm+' '+k)
            integers += 1
    check(len(errors)==260 and integers==27 and np.max(errors)<1e-10,'independent effects')
    return dict(points=len(errors),interval_endpoints=2*len(errors),counts=integers,max_abs=float(np.max(errors)))


def bridge_check(a,b):
    check(sha(DATA/'cohort.jsonl')==COHORT, 'cohort')
    # Manifest fields exclude derived motion for some releases. Use sealed clean rows.
    import torch
    r = read(OUT/'a_receipt.json')
    check(sha(DATA/'clean.pt')==r['panel']['caches']['clean'], 'clean seal')
    data = torch.load(DATA/'clean.pt',map_location='cpu',weights_only=True,mmap=True)
    rows = {x['sample_id']:x for x in data['rows']}
    check(len(rows)==23557,'unique IDs')
    with np.load(OUT/'b/scores.npz',allow_pickle=False) as scores:
        calls = {}
        for v,key in [('clean','sample_id'),('crf','crf_id')]:
            ids = scores[key].tolist()
            calls[v] = {m:{i for i,l in zip(ids,scores[v+'_'+m]) if l>b[m]['threshold']} for m in SPEC['b']['masks']}
    done = 0
    unique = {}
    for arm,groups in read(OUT/'bridge.json').items():
        universe, categories = set(), {}
        for seed in SEEDS:
            tag = f'{seed}-{arm}'
            path = OUT/'predictions'/(tag+'.npz')
            check(sha(path)==r['endpoints'][tag]['sha256'],'scores')
            with np.load(path,allow_pickle=False) as z:
                keys = [(i,seed) for i in z['sample_id'].tolist()]
                universe.update(keys)
                for code in ORDER:
                    categories.setdefault(code,set()).update(i for i,s in zip(keys,z[code]) if s>a[tag]['threshold'])
        real = {p for p in universe if name(rows[p[0]])==REAL}
        low = {p for p in real if rows[p[0]]['mean_motion']<=SPEC['motion_lte']}
        scopes = {'held':{p for p in universe if name(rows[p[0]]) in HELD}, REAL:real,'low':low,'other':real-low}
        x,y = categories['000'],categories['111']
        targets = dict(persistent=universe-x-y,lost=x-y,corrected=y-x,retained=x&y,
                       clean_negative=universe-x,crf_negative=universe-y,
                       R_both=(x-y-categories['100'])&categories['011'],
                       D_both=(x-y-categories['010'])&categories['101'])
        unique[arm] = {}
        for g,scope in scopes.items():
            for k,selected in targets.items():
                take = selected & scope
                entry = groups[g][k]
                check(len(take)==entry['n'] and len({i for i,s in take})==entry['unique_video'],'case units')
                by_view = {}
                for v,probes in calls.items():
                    by_mask = {}
                    for m,positives in probes.items():
                        hit = {i for i,s in take if i in positives}
                        hist = {str(n):sum(sum(i in positives for s in SEEDS if (i,s) in take)==n
                                           for i in {z for z,_ in take}) for n in range(1,len(SEEDS)+1)}
                        by_mask[m] = dict(hit_pairs=sum(i in positives for i,s in take),
                                          any_seed_videos=len(hit), video_seed_hist=hist)
                    by_view[v] = by_mask
                unique[arm].setdefault(g,{})[k] = dict(n=entry['n'],videos=entry['unique_video'],views=by_view)
                done += 2
                for v,probes in calls.items():
                    for m,positives in probes.items():
                        check(sum(i in positives for i,s in take)==entry[v][m],'conditional hits')
                        done += 1
                    for sub in ('011','101','110'):
                        new,old = probes['111'],probes[sub]
                        check([sum(i in diff for i,s in take) for diff in (new-old,old-new)]==entry[v]['111-'+sub],
                              'unique hits')
                        done += 2
    return done,unique


def main():
    free(OUT)
    v = version()
    hashes = {}
    def get(f):
        path = OUT/(f+'.json')
        hashes[f] = sha(path)
        return read(path)
    ar,ast,ai,br,bi,jr = [get(k) for k in ('a_receipt','a_statistics','a_independent','b/receipt',
                                          'b/independent','bridge_receipt')]
    for r in (ar,ast,ai,br,bi,jr):
        check(r['verified'] and all(r[k]==v[k] for k in ('run','config','plan')), 'run identity')
        check(sha(OUT/'code'/r['commit']/'code.tar')==r['archive'], 'archived code')
    check(ai['receipt']==ast['receipt']==hashes['a_receipt'] and ar['baseline']==sha(OUT/'a_baseline.json') and
          br['files']==bi['files'] and hashes['b/receipt']==bi['receipt'] and
          jr['a']==hashes['a_statistics'] and jr['b']==hashes['b/independent'], 'audit provenance')
    get('a_baseline')
    for rec in (ast,jr):
        for f,h in rec['files'].items():
            check(sha(OUT/(f+'.json'))==h, 'aggregate '+f)
            hashes[f] = h
    for f,h in br['files'].items():
        check(sha(OUT/'b'/f)==h, 'B '+f)
    first = reconcile(get('a_estimates'),ai,get('a_counts'))
    get('b/intervals')
    joint,union = bridge_check(get('a_cells'),get('b/summary'))
    pin(OUT/'bridge_union.json',union)
    hashes['bridge_union'] = sha(OUT/'bridge_union.json')
    obj = dict(**v,verified=True,files=hashes,a=first,b=bi['checked'],joint_integers=joint,
               draws=SPEC['resamples'],arms=SPEC['arms'],seeds=SPEC['seeds'],free_bytes=free(OUT))
    pin(OUT/'verification.json',obj)
    print('aggregates confirmed',first,joint,sha(OUT/'verification.json'))


if __name__=='__main__':
    main()
