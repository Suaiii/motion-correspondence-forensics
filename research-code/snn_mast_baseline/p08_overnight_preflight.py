"""Verify that interrupted execution reproduces an uninterrupted GPU trajectory."""
import argparse
from pathlib import Path

import numpy as np
import torch

from p08_overnight import read, report, verify_stamp
from run import digest


def compare(ref, other):
    weights, scores = 0., 0.
    a, b = (torch.load(p / 'update8' / 'checkpoint.pt', map_location='cpu', weights_only=True) for p in (ref, other))
    if a['sampler'] != b['sampler'] or a['scheduler'] != b['scheduler'] or a['visits'] != b['visits']:
        raise ValueError('Training order, scheduler or sample count changed')
    for k, x in a['model'].items():
        weights = max(weights, (x.double() - b['model'][k].double()).abs().max().item())
    with np.load(ref / 'update8' / 'scores.npz') as x, np.load(other / 'update8' / 'scores.npz') as y:
        for k in x.files:
            scores = max(scores, float(np.max(np.abs(x[k].astype(float) - y[k]))))
    return dict(max_weight_delta=weights, max_score_delta=scores,
                max_loss_delta=max(abs(x['loss'] - y['loss']) for x,y in zip(a['history'],b['history'],strict=True)),
                rng_exact=torch.equal(a['torch_rng'],b['torch_rng']) and all(torch.equal(x,y) for x,y in zip(a['cuda_rng'],b['cuda_rng'],strict=True)))


def verify(base, prov):
    dst = {key:base/'preflight'/key for key in ('torch','triton','resumed')}
    receipt, ends, plans = {}, {}, {}
    for label, path in dst.items():
        key = dict(**prov, atan_backward='torch' if label=='torch' else 'triton', seed=17, arm='i1d1', protocol='smoke')
        receipt[label] = verify_stamp(path,key,8)
        ends[label] = read(path/'complete.json')
        pr = read(path/'progress.json'); plans[label] = pr['plan']
        if ends[label]['stop']!=8 or pr['state']!='complete' or pr['restored']!=(label=='resumed'):
            raise ValueError(f'Unexpected completion or restore flag: {label}')
        if digest(path/'update8'/'receipt.json')!=ends[label]['receipts']['8']:
            raise ValueError(f'Completion receipt hash changed: {label}')
    if not (ends['torch']['next']==ends['triton']['next']==ends['resumed']['next'] and
            plans['torch']==plans['triton']==plans['resumed']):
        raise ValueError('Resumed next batch or schedule mismatch')
    resume=compare(dst['triton'],dst['resumed']); backend=compare(dst['torch'],dst['triton'])
    deltas=('max_weight_delta','max_score_delta','max_loss_delta')
    if any(resume[k]!=0 for k in deltas) or not resume['rng_exact']:
        raise ValueError(f'Restored trajectory changed: {resume}')
    if any(backend[k]>2e-6 for k in deltas):
        raise ValueError(f'Registered backend equivalence failed: {backend}')
    times = {k: {'train_seconds':r['train_seconds'], 'videos_per_second':r['videos_per_second'],
                 'peak_allocated_bytes':r['peak_allocated_bytes']} for k,r in receipt.items()}
    return dict(**prov, status='passed', resume=resume, backend=backend, timing=times, smoke_next=ends['triton']['next'],
                simulated_3060_endpoint=plans['triton'], smoke_stop=8, resume_from=4)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('commit'); a=p.parse_args()
    cfg=read(a.config); base=Path(cfg['run'])
    prov=dict(run=cfg['run'], config_sha256=digest(a.config), code_commit=a.commit,
              cache_sha256=cfg['views']['exact']['sha256'], torch_version=str(torch.__version__))
    result=verify(base,prov); report(base/'preflight'/'admission.json',result); print(result,flush=True)


if __name__=='__main__': main()
