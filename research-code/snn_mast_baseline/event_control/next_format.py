"""Recount native intersections using manifests alone; no model predictions."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
import json

from next_kval import HERE, SRC, RUN, lines, need, save, sha


def key(x):
    return (x['width'],x['height'],str(Fraction(x['fps'])),x['codec'],x['pix_fmt'])


def common(r,f):
    joint = r.keys() & f.keys()
    m = {k:min(r[k],f[k]) for k in joint}
    total = sum(m.values())
    return dict(cells=len(joint), real_matched=sum(r[k] for k in joint),
                fake_matched=sum(f[k] for k in joint), mass=total,
                real_ess=(total**2/sum(m[k]**2/r[k] for k in joint) if total else None))


def run():
    p0 = RUN.parent/'p0/inventory1'
    receipt = json.loads((p0/'receipt.json').read_bytes())
    cfg = json.loads((HERE/'run.json').read_bytes())
    need(sha((HERE/'run.json').read_bytes())==receipt['config'],'P0 config')
    for k in ('inventory','subjects','support'):
        need(sha((p0/(k+'.json')).read_bytes())==receipt['files'][k],k)
    old = json.loads((p0/'subjects.json').read_bytes())
    edges = json.loads((p0/'inventory.json').read_bytes())['edges']
    ref = json.loads((p0/'support.json').read_bytes())
    roster = json.loads((RUN/'admission.json').read_bytes())['diagnose']
    need(sha((RUN/'diagnose.jsonl').read_bytes())==roster['digest'],'new data')
    fresh = lines(RUN/'diagnose.jsonl')
    need(len(fresh)==len({x['uid'] for x in fresh})==2000,'new IDs')
    ids = {x['id'] for x in old}
    need(len(old)==len(ids)==8876,'old IDs')
    media = {}
    for k in ['pilot','full']:
        p = SRC/'survey'/(k+'.jsonl')
        need(sha(p.read_bytes())==cfg['seals'][k],'source info')
        for x in lines(p):
            if x['sample_id'] in ids:
                need(not x['reject'] and x['sample_id'] not in media,'invalid or duplicate')
                media[x['sample_id']] = key(x)
    need(set(media)==ids,'survey coverage')
    p = SRC/'cohort.jsonl'
    need(sha(p.read_bytes())==cfg['seals']['cohort'],'cohort')
    src = {x['sample_id']:x['generator'] or x['real_source'] for x in lines(p)
           if x['split']=='development_test'}
    for x in old:
        need(src[x['id']]==x['name'] and media[x['id']]==key(x)
             and bisect_left(edges,x['motion'])==x['bin'],'subject')
    counts = {s:Counter(key(x) for x in old if x['name']==s)
              for s in cfg['source_names']+[cfg['real']]}
    strat = {s:Counter(key(x)+(x['bin'],) for x in old if x['name']==s) for s in counts}
    r = counts[cfg['real']]
    t = Counter(map(key,fresh))
    out = {}
    for s in cfg['source_names']:
        f = counts[s]
        a = common(r,f)
        b = common(strat[cfg['real']],strat[s])
        for level,z in [('strict',a),('strict_motion',b)]:
            for name,value in z.items():
                prev = ref[level]['sources'][s][name]
                need(prev==value or (prev is not None and value is not None
                                     and abs(prev-value)<1e-8),'prior overlap')
        top,n = min(f.items(),key=lambda it:(-it[1],it[0]))
        out[s] = dict(total=sum(f.values()), top=top, top_n=n, old_top_n=r[top],
                      new_top_n=t[top], old=a, old_motion=b, new=common(t,f))
    result = dict(code=HERE.name, subject_seal=receipt['files']['subjects'], roster=roster,
                  distinct_old=len(r),distinct_new=len(t),source=out)
    save(RUN/'format.json',json.dumps(result,indent=2).encode())
    print(json.dumps({s:[d['top'],d['top_n'],d['new']['mass']] for s,d in out.items()}))


if __name__=='__main__':
    run()
