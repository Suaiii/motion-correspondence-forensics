"""Post-hoc description on the semantic head's frozen paired error partition.

These groups are defined without using any evaluated temporal score. A selected
failure subset is not a stand-alone validation endpoint. Always report the cost
on semantic successes and on real videos alongside recovered detections.
"""
import numpy as np
from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import MODELS, SEEDS, REAL, HELD, SOURCES, endpoint, load_refs, subsets, take
from exchange import fusion_scores, thresholded

VIEWS=('clean','crf32')


def count(labels,a,b,c,d):
    # a/b: semantic clean/CRF correctness, c/d: candidate clean/CRF correctness.
    out={}
    for prefix,which in [('nine',np.isin(labels,HELD)),('real',labels==REAL),
                         *((k,labels==k) for k in SOURCES if k!=REAL)]:
        q={}
        for tag,mask in [('both',a&b),('lost',a&~b),('corrected',~a&b),('missed',~a&~b)]:
            m=which&mask
            q[tag] = dict(n=int(m.sum()),clean=int(c[m].sum()),crf=int(d[m].sum()),
                          both=int(np.sum(c[m]&d[m])),neither=int(np.sum(~c[m]&~d[m])))
        check(sum(x['n'] for x in q.values())==int(which.sum()),'not a partition')
        out[prefix]=q
    check([out['nine'][x]['n'] for x in ('both','lost','corrected','missed')]==[4954,722,29,1171],
          'semantic subset changed')
    check([out['real'][x]['n'] for x in ('both','lost','corrected','missed')]==[1886,7,45,62],
          'semantic true negatives changed')
    return out


def main():
    import torch
    torch.set_num_threads(2)
    free(ROOT)
    version=snapshot()
    rows,data=load_material()
    sets=subsets(rows)
    ids=sets['crf32']
    labels=np.asarray([name(rows[i]) for i in ids])
    fake=labels!=REAL
    refs,hashes=load_refs(rows,data,sets,VIEWS)
    sem={v:refs[v]['semantic'] for v in VIEWS}
    def correct(x):
        v=thresholded(x,sets,VIEWS)
        return [(take(v[k],ids).astype(bool)==fake) for k in VIEWS]
    a,b=correct(sem)
    cells={}
    summary={}
    for arm in MODELS:
        for seed in SEEDS:
            x,_=endpoint(seed,arm,VIEWS,hashes,sets)
            for kind,pred in [('raw',x),('fusion',fusion_scores(sem,x,sets))]:
                c,d=correct(pred)
                key=f'{arm}/{kind}/{seed}'
                cells[key]=count(labels,a,b,c,d)
                compact={}
                for group in ('nine','real'):
                    q=cells[key][group]
                    recover=q['missed']['crf']+q['lost']['crf']
                    lose=sum(q[t]['n']-q[t]['crf'] for t in ('both','corrected'))
                    select=np.isin(labels,HELD) if group=='nine' else ~fake
                    check(recover-lose==int(d[select].sum())-int(b[select].sum()), 'net changes')
                    compact[group]=dict(on_semantic_loss=q['lost']['crf'],both_on_semantic_loss=q['lost']['both'],
                        on_semantic_persistent_error=q['missed']['crf'],wrong_on_semantic_success=lose,
                        recovered=recover,net_correct=recover-lose)
                summary[key]=compact
    target=ROOT/'control/repair'
    target.mkdir(exist_ok=True)
    pin(target/'cells.json',cells)
    pin(target/'summary.json',summary)
    pin(target/'receipt.json',dict(verified=True,commit=version['commit'],views=hashes,
        cells=sha(target/'cells.json'),summary=sha(target/'summary.json'),keys=len(cells),
        semantic_partitions={k:{name:x['n'] for name,x in cells['OD/raw/17'][k].items()}
                             for k in ('real','nine')}))
    print(len(cells),'paired rescue records')


if __name__=='__main__':
    main()
