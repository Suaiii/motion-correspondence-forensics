"""Export a small, reproducible model and audit all development and calibration rows."""
import torch
import numpy as np
import match_detector as detect
from match_robust import main,bal,fusion,ev,b,read,sha,check,lock_new,free,pin,pair,paired,CFG,OUT

DEST = main.OUT/'inference'


def release():
    info = main.version()
    torch.set_num_threads(2)
    check(read(OUT/'receipt.json')['balance']==CFG['balance']==sha(bal.OUT/'receipt.json') and
          read(bal.OUT/'receipt.json')['files']['models']==sha(bal.OUT/'models.json'),'source')
    rows,clean = ev.load_material()
    sets = paired.subsets(rows)
    refs,seals = paired.load_refs(rows,clean,sets,ev.VIEWS)
    semantic = {v:refs[v]['semantic'] for v in CFG['views']}
    temp = pair.load_scores('balance1',[CFG['primary']],rows,sets)[CFG['primary']]
    books = dict(semantic=semantic,temporal=temp,fusion=fusion.combined(semantic,temp,sets['calibration']))
    cal = {key:paired.take(tab['clean'],sets['calibration']) for key,tab in books.items()}
    sem = read(paired.REF.with_suffix('.json'))['model']['semantic']
    src = read(detect.counts.WEIGHTS)
    m = dict(method='balance1/'+CFG['primary'],operator='>',development_only=True,n_cal=1000,cuts={},
        semantic=[sem[k] for k in ('mean','scale','weights_bias')],
        temporal=read(bal.OUT/'models.json')[CFG['primary']],
        calibration={k:[float(q.mean()),float(max(q.std(),1e-6))] for k,q in cal.items() if k!='fusion'},
        **{k:src[k] for k in ('features_sha256','xclip_sha256','backbone_revision')})
    reports = {}
    for v in CFG['views']:
        data = clean if v=='clean' else torch.load(b.DATA/(v+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        ids = [x['sample_id'] for x in data['rows']]
        parts = [detect.predict(x.numpy(),m,y.numpy()) for x,y in
                 zip(data['residual'].split(64),data['video'].split(64),strict=True)]
        reports[v] = {}
        for k,ref in books.items():
            new = np.concatenate([d[k] for d in parts])
            old = paired.take(ref[v],ids)
            delta = float(np.max(np.abs(new-old)))
            cuts = b.cutoffs(cal[k])
            if v=='clean':
                idx = b.checks.align(ids,sets['calibration'])
                ranks = b.cutoffs(new[idx])
                check(all(np.array_equal(new[idx]==x,cal[k]==y) for x,y in zip(ranks,cuts)), 'boundary')
                m['cuts'][k] = ranks.tolist()
            flips = [int(((new>x)!=(old>y)).sum()) for x,y in zip(m['cuts'][k],cuts)]
            check(not any(flips) and delta<1e-8,'inference agreement')
            reports[v][k] = dict(n=len(ids),max_abs=delta,flips=flips,source_cuts=cuts.tolist())
        print(v,reports[v],flush=True)
    check(main.version()==info,'version')
    path = DEST/'trace_v1.json'
    pin(path,m)
    pin(DEST/'trace.json',dict(**info,verified=True,model=sha(path),results=reports,seals=seals,
        source=sha(OUT/'receipt.json'),bank=CFG['balance'],semantic=paired.REF_HASH,
        scripts={x:sha(detect.counts.HERE/x) for x in ['match_detector.py','match_predict.py']}))
    print('sealed',sha(DEST/'trace.json'))


if __name__=='__main__':
    free(DEST,32<<20)
    with lock_new(DEST/'trace.lock'):
        release()
