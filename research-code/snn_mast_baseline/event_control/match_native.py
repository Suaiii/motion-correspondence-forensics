"""Check deployment from source clips to all three decisions on each frozen view."""
import os
import numpy as np
import torch
import match_detector as detect
from match_video_check import task,source,tc,sha,read,pin,check,lock_new,GPU_LOCK,configure,SOURCES,name,DEST
from match_robust import CFG,OUT,bal,fusion,ev,b,pair,paired


def run():
    info = task.version()
    model = read(detect.WEIGHTS)
    rec = read(DEST/'trace.json')
    check(rec['verified'] and sha(detect.WEIGHTS)==rec['model'] and rec['source']==sha(OUT/'receipt.json') and
          all(sha(detect.counts.HERE/k)==v for k,v in rec['scripts'].items()),'specification')
    original,clean = ev.load_material()
    sets = paired.subsets(original)
    refs,_ = paired.load_refs(original,clean,sets,ev.VIEWS)
    sem = {v:refs[v]['semantic'] for v in CFG['views']}
    temp = pair.load_scores('balance1',[CFG['primary']],original,sets)[CFG['primary']]
    books = dict(temporal=temp,semantic=sem,fusion=fusion.combined(sem,temp,sets['calibration']))
    docs = source.panel()
    rows = [next(x for x in docs if name(x)==g) for g in SOURCES]
    uuid = task.gpu()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    configure()
    guard,device,wait = task.claim(uuid,'trace native path',DEST)
    import base
    reader = detect.Video(base.XC,device,model)
    results = {}
    for v in CFG['views']:
        errors = {k:[] for k in books}
        for row in rows:
            sid = row['sample_id']
            file = detect.Path(row['path']) if v=='clean' else tc.paths(sid)[0]
            key = row['expected_sha256'] if v=='clean' else read(tc.paths(sid)[1])['sha256']
            check(sha(file)==key,'media identity')
            raw,video,pts = reader(file)
            scores = detect.predict(raw,model,video)
            check(pts==row['native_pts'] and set(scores)==set(books),'timestamps')
            for k,values in scores.items():
                z = float(values[0])
                ref = books[k][v][sid]
                err = float(abs(z-ref))
                check(err<1e-8 and all((z>t)==(ref>c) for t,c in
                      zip(model['cuts'][k],rec['results'][v][k]['source_cuts'])),'native '+k)
                errors[k].append(err)
        results[v] = {k:dict(n=len(q),max_abs=max(q),flips=0) for k,q in errors.items()}
        print(v,results[v],flush=True)
    check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()),'lock')
    pin(DEST/'trace_native.json',dict(**info,verified=True,model=rec['model'],source=sha(DEST/'trace.json'),
        results=results,waiting=wait,selection='first sample ID in stress panel per source, both conditions'))


if __name__=='__main__':
    with lock_new(DEST/'native_trace.lock'):
        run()
