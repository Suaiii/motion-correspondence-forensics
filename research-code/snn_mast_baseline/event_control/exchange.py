"""Paired error exchanges at frozen thresholds, on exactly the same video IDs."""
import sys
import numpy as np
from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import VIEWS, MODELS, SEEDS, REAL, HELD, SOURCES, endpoint, load_refs, subsets, take
from rates import cutoffs


def changes(left,right,labels):
    result={}
    for g in SOURCES:
        mask=labels==g
        y=g!=REAL
        before=left[mask]==y
        after=right[mask]==y
        n=len(before)
        check(n>0,'no group')
        both=int(np.sum(before&after))
        lost=int(np.sum(before&~after))
        gained=int(np.sum(~before&after))
        neither=int(np.sum(~before&~after))
        check(both+lost+gained+neither==n,'transition partition')
        result[g]=dict(n=n,both=both,lost=lost,corrected=gained,missed=neither)
    return result


def thresholded(data,sets,views):
    c=cutoffs(take(data['clean'],sets['calibration']))[0]
    return {v:{i:(z>c) for i,z in data[v].items()} for v in views}


def describe(values, sets, rows):
    counts={}
    common = sorted(set(sets['scale320']) & set(sets['crf32']))
    check(sets['scale320']==sets['scale480'] and common, 'unpaired subset')
    for panel,ids,views in [('crf',sets['crf32'],['crf32']),('four',common,VIEWS[1:])]:
        labels=np.asarray([name(rows[i]) for i in ids])
        before=take(values['clean'],ids).astype(bool)
        for view in views:
            after=take(values[view],ids).astype(bool)
            rates=changes(before,after,labels)
            def mean(key):
                return float(np.mean([rates[g][key]/rates[g]['n'] for g in HELD]))
            counts[panel+'/'+view]=dict(groups=rates,n=len(ids),before=mean('both')+mean('lost'),
                after=mean('both')+mean('corrected'),lost=mean('lost'),corrected=mean('corrected'),
                fp_before=rates[REAL]['missed']+rates[REAL]['corrected'],
                fp_after=rates[REAL]['missed']+rates[REAL]['lost'])
    return counts


def compact(table):
    return {p:{key:z for key,z in vals.items() if key!='groups'} for p,vals in table.items()}


def compare_semantic(sem, temp, fusion, ids, rows, view):
    labels=np.asarray([name(rows[i]) for i in ids])
    a,b,c=[take(x[view],ids).astype(bool) for x in (sem,temp,fusion)]
    q=changes(a,b,labels)
    r=changes(a,c,labels)
    for k in SOURCES:
        g=labels==k
        y=k!=REAL
        # The two counts are relative to correct semantic predictions, and
        # remain distinct from a fusion error when both branches were correct.
        q[k]['fusion_rescued']=r[k]['corrected']
        q[k]['fusion_lost']=r[k]['lost']
        q[k]['fusion_new_error']=int(np.sum(g&(a==y)&(b==y)&(c!=y)))
    return q


def fusion_scores(sem,temp,sets):
    a,b=[take(x['clean'],sets['calibration']) for x in (sem,temp)]
    am,bm=a.mean(),b.mean()
    ast,bst=max(a.std(),1e-6),max(b.std(),1e-6)
    return {v:{i:.5*((sem[v][i]-am)/ast+(z-bm)/bst) for i,z in vals.items()} for v,vals in temp.items()}


def main(stage):
    free(ROOT)
    import torch
    torch.set_num_threads(2)
    check(stage in ('exref','exfull'),'unexpected stage')
    version=snapshot()
    rows,data=load_material()
    sets=subsets(rows)
    refs,hashes=load_refs(rows,data,sets,VIEWS)
    group={}
    raw_sem={v:refs[v]['semantic'] for v in VIEWS}
    sem=thresholded(raw_sem,sets,VIEWS)
    for k in ('semantic','statistics'):
        scores=thresholded({v:refs[v][k] for v in VIEWS},sets,VIEWS)
        group[k]=describe(scores,sets,rows)
    folder=ROOT/'control'/stage
    folder.mkdir(exist_ok=True)
    extra={}
    if stage=='exfull':
        full=ROOT/'control/full'
        rec=read(full/'receipt.json')
        check(rec['checked'] and hashes==rec['views'] and sha(full/'cells.json')==rec['files']['cells'],'review')
        cells=read(full/'cells.json')
        for s in SEEDS:
            for a in MODELS:
                key=f'{s}/{a}'
                x,_=endpoint(s,a,VIEWS,hashes,sets)
                b=thresholded(x,sets,VIEWS)
                c=thresholded(fusion_scores(raw_sem,x,sets),sets,VIEWS)
                for k,values in (('raw',b),('fusion',c)):
                    t=describe(values,sets,rows)
                    check(t['crf/crf32']['groups']==cells[key]['crf32']['transitions'][k],'CRF errors')
                    group[key+'/'+k]=t
                for v in ('clean','crf32'):
                    q=compare_semantic(sem,b,c,sets[v],rows,v)
                    for g,z in q.items():
                        target=cells[key][v]['complement'][g]
                        for i,j in [('lost','semantic_only'),('corrected','temporal_only'),('missed','both_wrong'),
                                    ('fusion_rescued','fusion_rescued'),('fusion_lost','fusion_lost'),
                                    ('fusion_new_error','fusion_new_error')]:
                            check(z[i]==target[j],'branch pairing')
                    extra[key+'/'+v]={}
                    for gset,name_ in [([REAL],'true'),(HELD,'held'),(['pika'],'pika')]:
                        extra[key+'/'+v][name_]={i:sum(q[g][i] for g in gset) for i in q[REAL]}
    files={}
    for fn,obj in [('details',group),('summary',{k:compact(t) for k,t in group.items()}),('rescue',extra)]:
        path=folder/(fn+'.json')
        pin(path,obj)
        files[fn]=sha(path)
    pin(folder/'receipt.json',dict(verified=True,commit=version['commit'],files=files,views=hashes))
    for k in ('semantic','statistics'):
        print(k,compact(group[k]))


if __name__=='__main__':
    main(sys.argv[1])
