"""Join frozen network decisions and held-out probe decisions by two keys. No fitting."""
import numpy as np
from event_split import SPEC, OUT, ORDER, RECORD, version
from event_split_stats import load_scores, ARMS, HELD, SEEDS, REAL
from common import check, free, pin, read, sha

MASKS = SPEC['b']['masks']


def align(ids,ancestors):
    p = OUT/'b'
    rec = read(p/'receipt.json')
    audit = read(p/'independent.json')
    check(rec['verified'] and audit['verified'] and audit['receipt']==sha(p/'receipt.json') and
          rec['files']==audit['files'] and all(sha(p/k)==h for k,h in rec['files'].items()) and
          rec['config']==sha(RECORD/'run.json') and rec['plan']==sha(RECORD/'PLAN.md') and
          rec['protocol']==sha(RECORD/'b/PROTOCOL.md'), 'B seals')
    b = read(p/'summary.json')
    views = []
    with np.load(p/'scores.npz',allow_pickle=False) as data:
        for v,key,ak in [('clean','sample_id','ancestor_id'),('crf','crf_id','crf_ancestor_id')]:
            keys = data[key].tolist()
            ix = {sid:i for i,sid in enumerate(keys)}
            check(len(ix)==len(keys)==rec['n_'+v] and set(ids)<=ix.keys(), 'probe identity')
            sel = [ix[sid] for sid in ids]
            check(np.array_equal(ancestors,data[ak][sel]),'probe ancestors')
            views.append({m:data[v+'_'+m][sel]>b[m]['threshold'] for m in MASKS})
    return views


def subsets(a):
    # The same clip may appear once per seed, but at most once in each seed.
    x = {k:a[...,j] for j,k in enumerate(ORDER)}
    loss = x['000'] & ~x['111']
    return dict(persistent=~x['000']&~x['111'],lost=loss,retained=x['000']&x['111'],
                corrected=~x['000']&x['111'],R_both=loss&~x['100']&x['011'],
                D_both=loss&~x['010']&x['101'],clean_negative=~x['000'],crf_negative=~x['111'])


def compare(sel,views,group):
    part = sel & group
    blocks = {'n':int(part.sum()),'unique_video':int(part.any(0).sum())}
    for key,v in zip(('clean','crf'),views):
        blocks[key] = {m:int((part&v[m]).sum()) for m in MASKS}
        # Compare exactly the same lost cases, including those eroded by a refit.
        for k in ('011','101','110'):
            added = int((part&v['111']&~v[k]).sum())
            removed = int((part&~v['111']&v[k]).sum())
            check(added-removed==blocks[key]['111']-blocks[key][k], 'probe accounting')
            blocks[key]['111-'+k] = [added,removed]
    return blocks


def summarize(a,views,masks):
    groups = subsets(a)
    out = {g:{k:compare(sel,views,ms) for k,sel in groups.items()} for g,ms in masks.items()}
    for g,ms in masks.items():
        n = len(a)*int(ms.sum())
        cells = out[g]
        check(sum(cells[k]['n'] for k in ('persistent','lost','retained','corrected'))==n,'joint count')
        for p,q in (('clean_negative','corrected'),('crf_negative','lost')):
            check(cells[p]['n']==cells['persistent']['n']+cells[q]['n'],'negative count')
            for v in ('clean','crf'):
                for m in MASKS:
                    check(cells[p][v][m]==cells['persistent'][v][m]+cells[q][v][m],'conditional count')
    return out


def main():
    free(OUT)
    v = version()
    r = read(OUT/'a_statistics.json')
    check(r['receipt']==sha(OUT/'a_receipt.json') and all(sha(OUT/(k+'.json'))==h for k,h in r['files'].items()),'A seals')
    cells,_,calls,ancestors,mask,ids = load_scores()
    check(cells==read(OUT/'a_cells.json'),'A regeneration')
    views = align(ids,ancestors)
    counts = read(OUT/'a_counts.json')
    scopes = {k:mask[k] for k in ('held',REAL,'low','other')}
    by_source = {g:mask[g] for g in HELD}
    by_arm,detail = {},{}
    for arm,a in zip(ARMS,calls):
        by_arm[arm] = summarize(a,views,scopes)
        details = detail[arm] = dict(source=summarize(a,views,by_source),seed={})
        for seed,y in zip(SEEDS,a):
            details['seed'][str(seed)] = summarize(y[None],views,scopes)
        for k,entry in by_arm[arm]['held'].items():
            if k in counts[arm]['full']['all']:
                check(counts[arm]['full']['all'][k]==entry['n'],'lost membership')
            for view in ('clean','crf'):
                for m in MASKS:
                    total = entry[view][m]
                    check(total==sum(s[k][view][m] for s in details['source'].values())==
                          sum(s['held'][k][view][m] for s in details['seed'].values()),'marginals')
    files = {}
    for k,obj in [('bridge',by_arm),('bridge_sources',detail)]:
        p = OUT/(k+'.json')
        pin(p,obj)
        files[k] = sha(p)
    pin(OUT/'bridge_receipt.json',dict(**v,verified=True,files=files,n=len(ids),masks=MASKS,
        a=sha(OUT/'a_statistics.json'),b=sha(OUT/'b/independent.json'),unit='video x seed',
        note='truth groups use fake calls as well; persistent on truth means two true negatives'))
    print('paired',len(ids),files)


if __name__=='__main__':
    main()
