"""CPU-only recovery for the A audit. Run with no flags to check without writing."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import json
import resource
import sys
from time import perf_counter,time
import verify
from contract import (CELLS,COND,HERE,OUT,RUN,atomic,check,label,read,report,sealed,sha,space,validate_snapshot)

ORIGINAL = RUN.parent/'15c94da42c71d0ba61be05e4b2fe05240490a41b'
ANCHORS = {
    'inputs.json':'36b3a1835dbbe5569010e559848b565fe8b1cbd5b8a6cfd8433ac89cdf9062ee',
    'exit.json':'12da16b4d669c4d5cce4aebab914b0f4efa0d2a8884a68a30af513c091ef0fb1',
    'stats.json':'9f140951b3524d48a3a2ee57620f05bbbf84a13af611cf803872d0a9ff50cbfe',
    'admitted12.json':'88a6478cc4c4b23f7c438c5e2c439ed7d5268cea74dec9d330ae4d1e0ad65ba3',
    'code.tar':'4a50940d934cdfb33a293683a1ff47b7ace190a67303ff0ad82ab01251a1f3ad',
    'logs/verify-1798125566002644630.log':'7b5e60a8362f0c75b545c61634e04b01908f1bef9695479fdc542fe7168e988a'
}


def main(write=False):
    started = perf_counter()
    snap = validate_snapshot()
    check(RUN!=ORIGINAL and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    for path,seal in ANCHORS.items():
        sha(ORIGINAL/path,seal)
    cpu = read(ORIGINAL/'inputs.json')
    check(cpu['snapshot']['config_sha256']==snap['config_sha256'] and cpu['snapshot']['prereg_sha256']==snap['prereg_sha256']
          and cpu['snapshot']['commit']==ORIGINAL.name and cpu['snapshot']['tar_sha256']==ANCHORS['code.tar'],'no change to prereg')
    for name in ('stats.py','contract.py','inputs.py','recount.py','intervention.py','replay.py','launch.py'):
        sha(ORIGINAL/'code'/HERE.relative_to(RUN/'code')/name,sha(HERE/name))
    failure = read(ORIGINAL/'exit.json')
    check(failure['exit_code']==1 and 'verify-' in failure['error'],'original stop')
    models = {}
    seals = read(ORIGINAL/'admitted12.json')['models']
    for cell in CELLS:
        tag = label(cell)
        f = ORIGINAL/'models'/tag
        r = sealed(f/'complete.json',seals[tag])
        check(r['commit']==ORIGINAL.name and r['inputs_sha256']==ANCHORS['inputs.json'] and
              r['unchanged'] and r['tag']==tag and r['status']=='pass' and r['verified']==2979,'model seal')
        sha(f/'selection.json',r['selection_sha256'])
        sha(f/'admission.json',r['admission_sha256'])
        models[tag] = r
    stats = read(ORIGINAL/'stats.json')
    logs = {p.stem:read(p) for p in sorted((ORIGINAL/'logs').glob('*.json'))}
    failed = logs.pop('verify')
    check(len(failed)==1 and failed[0]['exit']==1 and not failed[0]['gpu'],'first failure')
    calls = [i for v in logs.values() for i in v]
    for entry in [*calls,*failed]:
        sha(ORIGINAL/'logs'/entry['log'],entry['log_sha256'])
    check(all(x['exit']==0 for x in calls) and len(calls)==14,'inference, prep and statistics complete')
    audit_start = time()
    free = space()
    audit = verify.main(ORIGINAL)
    check(audit['status']=='pass' and audit['gate']==stats['gate'] and audit['values']==37800 and
          audit['stats_sha256']==ANCHORS['stats.json'] and audit['max_error']<1e-9,'full verification')
    print(json.dumps(dict(**audit,verification_commit=RUN.name)),flush=True)
    if not write:
        return
    check(not (OUT/'receipt.json').exists(),'already sealed')
    logs['verify'] = [dict(name='verify',start_unix=audit_start,exit=0,seconds=time()-audit_start,gpu=False,
                           free_start=free,free_end=space(),wait_s=0,commit=RUN.name)]
    gpu = [e for e in calls if e['gpu']]
    check(len(gpu)==12 and {e['name'] for e in gpu}==set(models),'locked matrix')
    paired_s = sum(x['replay_s']+x['replace_s'] for x in models.values())
    for name,meta in stats['tables'].items():
        src = ORIGINAL/'export'/(name+'.csv')
        sha(src,meta['sha256'])
        atomic(OUT/src.name,lambda f:f.write(src.read_bytes()),True)
        sha(OUT/src.name,meta['sha256'])
    metrics = dict(locked_calls=len(gpu),locked_wall_less_wait_s=sum(x['seconds']-x['wait_s'] for x in gpu),
            wait_s=sum(x['wait_s'] for x in gpu),prep_cpu_s=logs['inputs'][-1]['seconds'],
            statistics_cpu_s=logs['stats'][-1]['seconds'],audit_cpu_s=logs['verify'][-1]['seconds'],
            first_verification_failed_s=failed[0]['seconds'],original_to_stop_s=failure['ended_unix']-min(x['start_unix'] for x in calls),
            total_wall_s=time()-min(x['start_unix'] for x in calls),peak_bytes=max(x['peak_bytes'] for x in models.values()),
            min_free_bytes=min(space(),min(min(x['free_start'],x['free_end']) for x in calls)),
            audit_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            train_view_selection_s=sum(x['select_s'] for x in models.values()),replay_and_replace_s=paired_s,
            paired_clips_per_s=12*2979/paired_s,forward_clips=sum(x['forward_clips'] for x in models.values()),
            diagnostics_bytes=sum(p.stat().st_size for p in (ORIGINAL/'models').rglob('*') if p.is_file()))
    report(OUT/'receipt.json',dict(status='complete',exit_code=0,commit=ORIGINAL.name,training=False,conditions=COND,
           inputs=cpu,models=models,logs=logs,resources=metrics,stats=stats,verification=audit,
           original_stop=dict(exit=failure,first_verify=failed,anchors=ANCHORS),verification_snapshot=snap,
           recovery_s=perf_counter()-started,ended_unix=time(),
           independent_command=f'CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 {sys.executable} -B {HERE}/closeout.py'))
    report(OUT/'exit.json',dict(status='complete',exit_code=0,receipt_sha256=sha(OUT/'receipt.json'),
                                verification_commit=RUN.name,ended_unix=time()))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seal',action='store_true',help='Write verified tables once in the separate CPU-only run')
    main(cli.parse_args().seal)
