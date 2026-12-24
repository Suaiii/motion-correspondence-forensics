"""End-to-end in a temporary synthetic fixture. No project data, GPU, network or model training."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
import ar6_core as io
import ar6_verify as old
import ar7_core as core
import ar7_check_signal as crosscheck
import ar7_head as head
import ar7_signal as signal
import ar7_stats as stats
import ar7_verify as independent
from model import Detector
import ar7_run
import ar7_inputs


def exercise():
    core.check(ar7_run.CELLS==ar7_inputs.CELLS==core.CELLS,'endpoint schedule')
    rng = np.random.default_rng(1983)
    with tempfile.TemporaryDirectory(dir=core.HERE,prefix='ar7-synthetic-') as tmp, ExitStack() as stack:
        path = Path(tmp)
        b4,root = path/'fixture',path/'simulated-run'
        root.mkdir()
        dummy = {'endpoints':{}, 'panels':{str(n):{'cells':{}} for n in (989,993)}}
        prior = {'models':{}}
        cal = np.arange(400)
        dev = 400+rng.permutation(3*993).reshape(993,3).T
        panels = {n:dev[:,:n] for n in (989,993)}
        split = {'calibration':cal,'development_test':np.sort(dev.ravel())}
        for module in (io,old,core,head,signal,stats,independent,crosscheck):
            stack.enter_context(patch.object(module,'RUN',root))
        stack.enter_context(patch.object(io,'CODE',root/'code'))
        for module in (head,signal,stats,independent):
            stack.enter_context(patch.object(module,'check_run',lambda:None))
            if module!=independent:
                stack.enter_context(patch.object(module,'EXPORT',root/'export'))
                stack.enter_context(patch.object(module,'view_index',lambda:({},split)))
            if module!=signal:
                stack.enter_context(patch.object(module,'REFERENCE',dummy))
        for module in (head,independent):
            stack.enter_context(patch.object(module,'B4',b4))
        stack.enter_context(patch.object(independent,'R6',prior))
        for module in (core,stats):
            stack.enter_context(patch.object(module,'panel',lambda n,v:panels[n]))
        stack.enter_context(patch.object(independent,'independent_inputs',lambda checks:(cal.tolist(),split['development_test'].tolist(),panels)))
        def draws(gen,n):
            return np.vstack([np.ones(n,int),gen.multinomial(n,[1/n]*n,12)]).astype(np.int32)
        stack.enter_context(patch.object(independent,'multiplicities',draws))
        stack.enter_context(patch.object(stats.shared,'counts',draws))
        core.report(root/'inputs.json',{'status':'synthetic'})
        ids = np.arange(3379)
        seals = {}
        torch.manual_seed(99)
        model=Detector(True,True,width=16,depth=0)
        state={k:v for k,v in model.state_dict().items() if k.startswith(('auxiliary_head','anomaly_','gate_projection'))}
        for cell in core.CELLS:
            name=core.label(cell)
            tag=name+'-D'
            archive=b4/'models'/tag
            out=root/'models'/name
            for folder in (archive,out):
                folder.mkdir(parents=True)
            gates=rng.uniform(.1,.8,size=(3379,4,8,3)).astype('f')
            gates[:,1,:3]=gates[:,0,:3]
            gates[:,2:,:5]=gates[:,:1,:5]
            gates[:,2,5:]=gates[:,1,5:]
            t=model.read_gate_statistics(torch.from_numpy(gates.reshape(-1,8,3)))
            scores=model.auxiliary_head(t).detach().numpy().reshape(-1,4)
            paths=(t*model.auxiliary_head.weight).detach().numpy().reshape(len(ids),4,2,-1).sum(3)
            torch.save({'model':state},archive/'latest.pt')
            (archive/'complete.json').write_text('{}')
            np.savez(archive/'scores.npz',cal_indices=cal,dev_indices=split['development_test'],calibration=scores[:400,0],original=scores[400:,0])
            ref = {k+'_sha256':core.sha(archive/f) for k,f in [('checkpoint','latest.pt'),('receipt','complete.json'),('scores','scores.npz')]}
            dummy['endpoints'][tag]=ref
            prior['models'][name]={'state_sha256':'synthetic'}
            fixed=core.cuts(scores[:400,0])
            for n,rows in panels.items():
                rate=(scores[rows,0]>fixed[0]).mean(1)
                dummy['panels'][str(n)]['cells'][tag]=dict(zip(core.KINDS,rate if cell[1]=='H' else rate[[0,2,1]]))
            mad=np.zeros((len(ids),3,8,len(core.LAYERS)),dtype='f')
            dose=np.zeros((len(ids),4,8,len(core.DOSE)),dtype='f')
            for j,l in enumerate([3,5,5]):
                mad[:,j,l:]=.05
                dose[:,j+1,l:,1]=dose[:,j+1,l:,3]=17
            data=dict(rows=ids,gates=gates,logits=scores,paths=paths,dose=dose,mad=mad,
                      decisions=scores[...,None]>fixed,projection_mad=np.ones((len(ids),3),'f'))
            files=[]
            for part,take in [('cal',slice(400)),('dev',slice(400,None))]:
                fp=out/(part+'.npz')
                core.save(fp,**{k:z[take] for k,z in data.items()})
                files.append(dict(split=part,name=fp.name,n=len(ids[take]),sha256=core.sha(fp)))
            core.report(out/'complete.json',dict(tag=name,commit=root.name,state_sha256='synthetic',unchanged=True,
                files=files,layers=core.LAYERS,dose=core.DOSE,conditions=core.CONDITIONS,t0={k:dict(max_abs=0.) for k in ('cal','dev')},
                checkpoint_sha256=ref['checkpoint_sha256'],inputs_sha256=core.sha(root/'inputs.json')))
            seals[name]=core.sha(out/'complete.json')
        core.report(root/'admission12.json',dict(status='pass',commit=root.name,receipts=seals))
        signal.main()
        head.main()
        stats.main()
        result=independent.verify()
        core.check(result['status']=='pass' and result['comparisons']['max_error']<=1e-12 and
                   result['reconstructed_logits']==162192,'synthetic verification')
        print(json.dumps(dict(synthetic=True,bootstrap_test_draws=12,checks=result['comparisons'])))


if __name__=='__main__':
    torch.set_num_threads(1)
    exercise()
