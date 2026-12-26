"""Read-only recheck on a filesystem with the two frozen run roots. Prints aggregates only."""
import argparse
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path
import numpy as np

from match_low_check import run as check_one
from match_report import DOC, load, require


def seal(path, expected):
    with path.open('rb') as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda:handle.read(1<<20), b''):
            h.update(chunk)
    require(h.hexdigest()==expected, 'Mismatched archive '+path.name)


def inputs(runs):
    source = runs/'snn_event_20261225_v1'
    runs_dir = runs/load('run')['run']
    cohort = source/'data/cohort.jsonl'
    seal(cohort,'74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f')
    with cohort.open() as fh:
        rows = {r['sample_id']:r for r in map(json.loads,fh)}
    require(len(rows)==23557 and all(i==v['ancestor_id'] for i,v in rows.items()),'One row per ancestor')
    data = {}
    for key in ('factor1','balance1','align1'):
        path = runs_dir/key/'scores.npz'
        seal(path,load(key+'/receipt')['files']['scores'])
        with np.load(path,allow_pickle=False) as z:
            data[key] = {k:z[k] for k in z.files}
    trace = load('inference/trace')
    path = source/'eval/refs/refs.npz'
    seal(path,trace['semantic'])
    with np.load(path,allow_pickle=False) as arch:
        clean = dict(zip(arch['sample_id'],arch['semantic_logit'],strict=True))
    require(set(clean)==set(rows),'Semantic original cohort')
    path = source/'data/crf32.pt'
    seal(path,trace['seals']['crf32'])
    # This exact sealed archive stores sample_id and ancestor_id consecutively per row.
    # Read metadata literals without unpickling. Only storage 1 is the video feature.
    with zipfile.ZipFile(path) as z:
        ids = [v for _,v,_ in pickletools.genops(z.read('archive/data.pkl'))
               if isinstance(v,str) and v in rows]
        require(ids[::2]==ids[1::2]==data['balance1']['cids'].tolist() and
                len(ids)==21088 and len(set(ids))==10544,'CRF semantic order')
        video = np.frombuffer(z.read('archive/data/1'),dtype='<f4').reshape(10544,512)
    seal(DOC/'inference/trace_v1.json',trace['model'])
    offset,scale,w = map(np.asarray,load('inference/trace_v1')['semantic'])
    crf = np.sum((video-offset)/scale*w[:-1],axis=1)+w[-1]
    data['semantic'] = dict(clean=clean,crf32=dict(zip(ids[::2],crf,strict=True)))
    return rows,data


def source_counts(rows,data):
    ref = load('balance1/fused')
    raw = load('balance1/summary')
    errors = load('robust1/errors')
    model = load('inference/trace_v1')
    cal = sorted(k for k,v in rows.items() if v['split']=='calibration')
    sem, f = data['semantic'],data['balance1']
    keys = ('D_trace_rare','F_trace_rare','Z_trace_rare','D_count_rare','D_count_uniform','D_trace_uniform')
    def take(group,src):
        return np.array([src[i] for i in group])
    def group(i):
        return rows[i]['generator'] or rows[i]['real_source']
    ca = take(cal,sem['clean'])
    checked = matched = 0
    for key in keys:
        t = {v:dict(zip(f[s],f[key+'_'+v],strict=True)) for s,v in [('ids','clean'),('cids','crf32')]}
        cb = take(cal,t['clean'])
        def head(x,y):
            return 0.5*((x-ca.mean())/ca.std()+(y-cb.mean())/cb.std())
        limits = [np.sort(x)[[-51,-11]] for x in (ca,cb,head(ca,cb))]
        if key=='D_trace_rare':
            for h,q in zip(('semantic','temporal','fusion'),limits):
                require(np.max(np.abs(q-model['cuts'][h]))<1e-10,'Packaged threshold')
        for v in ('clean','crf32'):
            target = {i for i,a in rows.items() if a['split']=='development_test' and i in t[v]}
            require(len(target)==(10557 if v=='clean' else 10544),'Development set')
            for n in ref['semantic']['clean']['source']:
                cases = sorted(k for k in target if group(k)==n)
                a,b = take(cases,sem[v]),take(cases,t[v])
                y = head(a,b)
                for z,th,tab in zip((a,b,y),limits,(ref['semantic'],raw[key],ref[key])):
                    q = tab[v]['source'][n]
                    require(len(cases)==q['n'] and (z>th[0]).sum()==q['hits'] and
                            (z>th[1]).sum()==q['hits1'],'Source flag counts')
                    checked += 2
                paired = np.array([k in t['crf32'] for k in cases])
                left,right = a[paired]>limits[0][0],y[paired]>limits[2][0]
                e = errors[v]['mix_'+key+'-semantic'][n]
                for k,mask in [('both',left&right),('neither',~left&~right),
                               ('candidate_only',~left&right),('other_only',left&~right)]:
                    require(mask.sum()==e[k],'Same-item intersection '+k)
                    matched += 1
    return dict(arms=list(keys),view_source_cut_counts=checked,paired_intersection_counts=matched,
                target_5_and_1_verified=True,threshold_max_tolerance=1e-10)


def main():
    from match_pair_review import run as check_five
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True,help='Parent directory of the two frozen runs')
    args = parser.parse_args()
    rows,data = inputs(args.runs)
    five = check_five(DOC,rows,data)
    counts = source_counts(rows,data)
    low = check_one(DOC,rows,data)
    old = load('recheck1/checks')
    require(counts==old['source_flags'],'Different source coverage')
    for name,values in five.items():
        require(all(v==old['checks'][name][k] for k,v in values.items() if k!='max_abs'),
                'Different recheck coverage')
    for v,metrics in low['by_view'].items():
        for metric,items in metrics.items():
            for k,num in items.items():
                ref = load('recheck1/low')['by_view'][v][metric][k]
                require(np.allclose(num,ref,rtol=0,atol=1e-12),'1% paired statistics')
    print(json.dumps(dict(verified=True,checks=five,source_flags=counts,low=low),indent=2))


if __name__=='__main__':
    main()
