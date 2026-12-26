"""Exercise native video -> frozen X-CLIP -> spikes -> decisions, without reading labels in the scorer."""
import os
import numpy as np
import torch
import match_predict as deploy
import match_render as source
from match_render import task, tc, sha, read, pin, check, lock_new
from common import GPU_LOCK
from engine import configure
from rates import SOURCES
from material import name

DEST = task.OUT/'inference'


def run():
    info = task.version()
    model = read(deploy.WEIGHTS)
    rec = read(DEST/'receipt.json')
    check(rec['verified'] and sha(deploy.WEIGHTS)==rec['model'] and
          sha(deploy.HERE/'match_predict.py')==rec['script'],'published model')
    docs = source.panel()
    rows = [next(x for x in docs if name(x)==g) for g in SOURCES]
    uuid = task.gpu()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    configure()
    guard,device,wait = task.claim(uuid,'native path',DEST)
    results = {}
    scores = task.OUT/'bank4/scores.npz'
    check(sha(scores)==read(task.OUT/'bank4/receipt.json')['files']['scores'],'frozen score archive')
    import base
    with np.load(scores,allow_pickle=False) as z:
        for view,k in [('clean','ids'),('crf32','cids')]:
            m = dict(zip(z[k],z['D_count_'+view],strict=True))
            errors = []
            for row in rows:
                sid = row['sample_id']
                file = deploy.Path(row['path']) if view=='clean' else tc.paths(sid)[0]
                key = row['expected_sha256'] if view=='clean' else read(tc.paths(sid)[1])['sha256']
                check(sha(file)==key,'media identity')
                raw,pts = deploy.video(file,base.XC,device,model)
                logit = deploy.predict(raw,model)[0]
                check(pts==row['native_pts'] and abs(logit-m[sid])<1e-8,'native video replay')
                check(all((logit>model[k])==(m[sid]>c) for k,c in zip(['cut_5','cut_1'],model['training_implementation_cuts'])),
                      'native decision')
                errors.append(float(abs(logit-m[sid])))
            results[view] = dict(n=len(errors),max_abs=max(errors),flips=0)
            print(view,results[view],flush=True)
    check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()),'public lock')
    pin(DEST/'native.json',dict(**info,verified=True,model=rec['model'],source=sha(DEST/'receipt.json'),
        results=results,waiting=wait,selection='first sample ID in stress panel per source, both conditions'))


if __name__=='__main__':
    with lock_new(DEST/'native.lock'):
        run()
