"""Seal the first A3 pair using only engineering criteria, never development outcomes."""
import argparse
from pathlib import Path

import numpy as np

from a3_cohort import locked
from core import PROJECT, SUMMARY, read, report, require, sha


def admit(config, commit):
    c=read(config); root=PROJECT/c['run']; old=read(SUMMARY); idx=locked(c); digest=sha(config)
    require(read(root/'first-exit.json')==dict(exit=0,commit=commit,config_sha256=digest) and (root/'first-recovery.status').read_text().strip()=='0','First queue did not finish normally')
    paths=['cohort.json','resume-check.json','first-exit.json','first-recovery.status']
    require(read(root/'cohort.json')['config_sha256']==digest and read(root/'resume-check.json')['passed'],'Cohort or restart gate')
    timing={}; arms={}
    for arm in c['arms']:
        frozen='i1'+arm[2:]; root_arm=root/'curves/seed101'/arm; stamp=root_arm/'update918'
        f=f'frozen-{frozen}.json'; e=f'equivariant-{arm}.json'; j=f'jobs/101-{arm}-full.json'; r=read(stamp/'receipt.json'); v=read(root_arm/'audit.json'); t=read(root/j); prior=old['matrix']['101'][frozen]['checkpoints']['918']
        z=read(root/f); eq=read(root/e); end=read(root_arm/'complete.json'); rr=sha(stamp/'receipt.json'); require(z['pass'] and z['max_abs']==[0.,0.] and z['zero_decision_changes'] and z['cal_rows']==400 and z['full_replay_rows']==3000,'Frozen control')
        require(eq['n']==8 and eq['pre_ema'] and eq['max_delta']<=1e-5,'Pre-EMA equivariance')
        require(r['code_commit']==commit and r['config_sha256']==digest and v['pass_'] and v['receipt_sha256']==rr==end['receipts']['918'] and end['stop']==918 and end['exit_code']==t['exit']==0,'Endpoint seal')
        require(v['plan']['full_updates']==3230 and v['plan']['per_epoch']==323 and v['plan']['tails']==170 and v['plan']['endpoint']==918 and v['plan']['endpoint_tails']==48 and r['visits']==prior['visits'] and r['initial_sha256']==prior['initial_sha256'] and r['next_lr']==prior['next_lr'] and r['tau_inactive'],'Frozen trajectory comparison')
        require(sha(stamp/'scores.npz')==r['scores_sha256'] and sha(stamp/'checkpoint.pt')==r['checkpoint_sha256'],'Artifact hash mismatch')
        with np.load(stamp/'scores.npz',allow_pickle=False) as a:
            cal=a['calibration']; dev=a['exact']; require(np.array_equal(a['dev_indices'],idx) and cal.shape==(400,) and dev.shape==(2988,) and np.isfinite(cal).all() and np.isfinite(dev).all(),'Score shape or nonfinite')
            require(all(r['thresholds'][k]['threshold']==float(np.sort(cal)[-rank]) for k,rank in [('0.05',21),('0.01',5)]),'Strict original thresholds')
        timing[arm]=dict(train_s=r['train_seconds'],wall_s=t['wall_s'],wait_s=t['wait_s'],io_setup_s=v['io_setup_s'],peak_bytes=r['peak_allocated_bytes'],free_bytes=v['free_bytes'])
        arms[arm]=dict(initial_sha256=r['initial_sha256'],train_order_sha256=v['plan']['train_order_sha256'],next_lr=r['next_lr'],visits=r['visits'],tau_inactive=r['tau_inactive'],stateless_max_abs=eq['max_delta'],frozen_replay_max_abs=z['max_abs'])
        paths.extend((f,e,j,str((stamp/'receipt.json').relative_to(root)),str((root_arm/'audit.json').relative_to(root)),str((root_arm/'complete.json').relative_to(root))))
    require(arms[c['arms'][0]]['train_order_sha256']==arms[c['arms'][1]]['train_order_sha256'],'Pair order')
    result=dict(passed=True,config_sha256=digest,replay_and_training_commit=commit,criteria='engineering_only',arms=arms,timing=timing,remaining_models=26,estimated_remaining_seconds=13*sum(t['wall_s'] for t in timing.values()),receipts={f:sha(root/f) for f in paths})
    target=root/'first-admission.json'
    require(not target.exists() or read(target)==result,'Existing first seal differs')
    if not target.exists():report(target,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('commit');a=p.parse_args();admit(a.config,a.commit)
