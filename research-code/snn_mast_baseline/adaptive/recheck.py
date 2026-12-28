"""Second implementation: scalar thresholds, pair comparisons, direct weighted bootstrap sums."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

from setup13 import CFG, DATA, ROOT, RUNS, SEEDS, VIEWS, check, folder, read, sha, write

E = CFG['eval']
SOURCES = list(E['source_counts'])


def roster():
    cohort = [json.loads(line) for line in (RUNS/CFG['input']['base']/'cohort.jsonl').read_text().splitlines()]
    raw = torch.load(DATA/'clean.pt',weights_only=True,mmap=True,map_location='cpu')['rows']
    mult = {r['sample_id']:r['mean_motion'] for r in raw}
    true,cal,pika,wild = [],[],[],[]
    fake = {key:[] for key in SOURCES}
    for row in cohort:
        key = row['sample_id']
        if row['split']=='calibration':
            cal.append(key)
        elif row['split']=='development_test':
            if row['label']==0:
                true.append(key)
            elif row['generator']=='pika':
                pika.append(key)
            elif row['generator']=='WildScrape':
                wild.append(key)
            else:
                fake[row['generator']].append(key)
    low = sorted(true,key=mult.__getitem__)[:200]
    check(len(set(true))==2000 and len(cal)==1000 and len(pika)==1000 and
          all(len(fake[k])==n for k,n in E['source_counts'].items()), 'cohort')
    return true,cal,pika,wild,low,fake


def files(queue):
    with np.load(DATA/'anchors.npz',allow_pickle=False) as a:
        for key in CFG['screen']['replacement']['each_against']:
            yield key,[dict(zip(a[i].tolist(),a[key+'_'+v].tolist(),strict=True))
                      for i,v in zip(('ids','cids'),VIEWS,strict=True)]
    for row in queue['endpoints']:
        seed,cell = row['seed'],row['cell']
        with np.load(folder(seed,cell)/'scores.npz',allow_pickle=False) as a:
            yield f'{cell}_{seed}',[dict(zip(a[v+'_ids'].tolist(),a[v].tolist(),strict=True)) for v in VIEWS]


def metrics(scores,cut,cut1,groups,paired):
    true,_,pika,wild,low,fake = groups
    def select(items):
        return np.array([scores[i] for i in items])
    def rate(items,t):
        return sum(scores[i]>t for i in items)/len(items)
    real = select(true)
    pivot = sorted(real)[1900]
    frac = (100-sum(real>pivot))/sum(real==pivot)
    recalls,equal,auc,second = [],[],[],[]
    for source in SOURCES:
        z = select(fake[source])
        recalls.append(rate(fake[source],cut))
        second.append(rate(fake[source],cut1))
        equal.append(((z>pivot).sum()+frac*(z==pivot).sum())/len(z))
        auc.append(((z[:,None]>real).sum()+.5*(z[:,None]==real).sum())/(len(z)*len(real)))
    return [cut,cut1,np.mean(recalls),np.mean(equal),np.mean(auc),rate(true,cut),rate(low,cut),
            rate(pika,cut),np.mean(recalls[:-1]),rate([i for i in wild if i in scores],cut),
            rate(paired,cut),np.mean(second),rate(true,cut1),*recalls]


def resampling(groups):
    true,cal,_,_,_,fake = groups
    rng = np.random.default_rng(E['rng'])
    def histogram(n):
        return rng.multinomial(n, [1/n]*n, E['draws']).astype(np.int16)
    seeds = histogram(3)
    calibration = histogram(len(cal))
    counts = {k:histogram(len(fake[k])) for k in SOURCES}
    counts['real'] = histogram(len(true))
    def draw(scores,cut):
        raw = np.array([scores[0][i] for i in cal])
        asc = raw.argsort()
        ranks = (calibration[:,asc].cumsum(1,dtype=np.int16)<950).sum(1)
        recal = raw[asc[ranks],None]
        parts = []
        for sco in scores:
            src = []
            for k in SOURCES+['real']:
                z = np.array([sco[i] for i in (true if k=='real' else fake[k])])[None]
                a = (counts[k]*(z>cut)).sum(1)/z.size
                b = (counts[k]*(z>recal)).sum(1)/z.size
                src.append([a,b])
            parts.append(np.concatenate([np.mean(src[:-1],axis=0),src[-1]]))
        return np.stack(parts)
    return seeds, draw


def verify_bounds(result,boots):
    def contrast(key):
        keys = {'G':['S13','C13'],'L_S':['S13','S13K'],'L_C':['C13','C13K'],'locked':['S13K','C13K']}
        if key=='interaction':
            return contrast('G')-contrast('locked')
        left,right = keys.get(key,key.split(' vs '))
        return boots[left]-boots[right]
    errors = []
    for key,report in result['effects'].items():
        a,b = contrast(key)
        for v,q in zip([*VIEWS,'shift'],(a,b,b-a),strict=True):
            for field,values in zip(('fixed','recalibrated','fpr','recalibrated_fpr'),q,strict=True):
                errors.extend(abs(np.quantile(values,[.025,.975])-report[v][field][1:]))
    check(max(errors)<1e-10,('interval mismatch',max(errors)))
    return len(errors),float(max(errors))


def main(dst):
    seal = read(dst/'receipt.json')
    check(all(sha(dst/f)==v for f,v in seal['files'].items()),'summary hash')
    result,queue = read(dst/'result.json'),read(ROOT/'complete.json')
    groups = roster()
    _,cal,_,wild,_,fake = groups
    ids = sum(fake.values(),[])
    with (dst/'scores.csv').open() as f:
        reader = csv.reader(f)
        next(reader)
        expected = {(r[0],r[1]):np.asarray(r[2:],dtype=float) for r in reader}
    check(len(expected)==32,'expected summary rows')
    seeds,draw = resampling(groups)
    errors,bootstrap,decisions = [],{},{}
    for key,maps in files(queue):
        cuts = sorted(maps[0][i] for i in cal)
        cut,cut1 = cuts[949],cuts[989]
        paired = set(wild).intersection(maps[1])
        check(len(paired)==668,'paired WildScrape')
        for view,scores in zip(VIEWS,maps,strict=True):
            errors.extend(abs(expected[key,view]-metrics(scores,cut,cut1,groups,paired)))
        decisions[key] = np.array([[scores[i]>cut for i in ids] for scores in maps])
        bootstrap[key] = draw(maps,cut)
    check(max(errors)<1e-10,('point discrepancy',max(errors)))
    boots = {}
    old = decisions['D_P6']
    for key,stats in result['stats'].items():
        tags = stats['tags']
        if len(tags)==1:
            boots[key] = bootstrap[key]
        else:
            check(tags==[f'{key}_{seed}' for seed in SEEDS], 'seed ordering')
            boots[key] = sum(bootstrap[k]*seeds[:,j] for j,k in enumerate(tags))/3
        for j,tag in enumerate(tags):
            h = decisions[tag].all(0)
            ex = result['exchange'][key]
            for base,label in [(~old.any(0),'old_missed_both'),(old[0]&~old[1],'old_only_missed_crf')]:
                check((h&base).sum()==ex[label]['both'][j][0], 'old miss counts')
            check((h&~old.all(0)).sum()==ex['both_detected']['added'][j][0] and
                  (~h&old.all(0)).sum()==ex['both_detected']['lost'][j][0],'added/lost')
    n,gap = verify_bounds(result,boots)
    check(not (dst/'recheck.json').exists(),'already checked')
    write(dst/'recheck.json',dict(verified=True,implementation=sha(Path(__file__)),receipt=sha(dst/'receipt.json'),
          compared_points=len(errors),max_point_error=float(max(errors)),interval_ends=n,max_interval_error=gap,
          verified_miss_groups=[int((~old.any(0)).sum()),int((old[0]&~old[1]).sum())],
          scope='second implementation, same investigator; fixed/recalibrated recall and FPR intervals'))
    print('rechecked',len(errors),n,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
