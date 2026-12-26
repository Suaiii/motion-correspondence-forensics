"""Audit existing training records; never run inference or alter an endpoint."""
import numpy as np
from material import ROOT, check, free, pin, read, sha, snapshot
from paired import MODELS, SEEDS, TRAIN, VIEWS


def summarize(arm, d):
    t=read(d/'trained.json')
    check(t['verified'] and t['steps']==1880 and t['visits']==120000 and t['tails']==10 and
          t['identity']['arm']==arm and t['state_sha256']!=t['identity']['initial'] and
          t['sha256']==sha(d/t['file']), 'invalid checkpoint')
    gradients=list(t['first_gradients'].values())
    check(min(gradients)>0 and np.isfinite(gradients).all(), 'broken initial gradient')
    out=dict(initial_grad_min=min(gradients),initial_grad_max=max(gradients),
             n_parameters=t['identity']['parameters'],train_s=t['train_seconds'],
             visits_per_s=t['examples_per_sec'],peak_device_bytes=t['peak_allocated'],
             gpu_wait=t['setup']['wait_s'],state=t['state_sha256'],n_updates=t['steps'])
    for stage in ('initial','terminal'):
        file=d/(stage+'_diagnostics.json')
        x=read(file)
        q=dict(sha256=sha(file))
        def avg(group,field):
            a=np.array(x[group][field])
            check(a.shape==(8,) and np.isfinite(a).all(),'diagnostic time axis')
            return float(a[1:].mean())
        q['gate_mean']=avg('gate','mean')
        q['gate_near_zero']=avg('gate','le_001')
        q['gate_near_one']=avg('gate','ge_099')
        if arm!='AN':
            q.update(off_grid=avg('levels','off_grid'),grid_bin=[avg('levels',f'bin_{j}') for j in range(5)],
                     write_high=avg('write','ge_099'),write_low=avg('write','le_001'))
            check((q['off_grid']==0)==(arm[1]=='D') and abs(sum(q['grid_bin'])-1)<1e-5,
                  'input switch did not match the named arm')
        out[stage]=q
    return out


def main():
    free(ROOT)
    version=snapshot()
    report={}
    for s in SEEDS:
        for a in MODELS:
            path=TRAIN/f'seed{s}'/a
            x=summarize(a,path)
            x['predict_s']={v:read(path/(v+'.ready.json'))['timing']['seconds'] for v in VIEWS}
            report[f'{s}/{a}']=x
    check(len({v['state'] for v in report.values()})==27, 'repeated learned states')
    totals={}
    for key,arms in [('primary',MODELS[:6]),('continuous',MODELS[6:8]),('dense',MODELS[8:])]:
        cells=[report[f'{s}/{a}'] for s in SEEDS for a in arms]
        totals[key]=dict(n=len(cells),train_s=sum(x['train_s'] for x in cells),
                         predict_s=sum(sum(x['predict_s'].values()) for x in cells),
                         max_peak_device_bytes=max(x['peak_device_bytes'] for x in cells))
    pin(ROOT/'control/health.json',dict(verified=True,commit=version['commit'],n_models=len(report),
        diagnostic_scope='first eight training samples, t=1..7 per model; no development outcomes',
        totals=totals,models=report))
    print(totals)


if __name__=='__main__':
    main()
