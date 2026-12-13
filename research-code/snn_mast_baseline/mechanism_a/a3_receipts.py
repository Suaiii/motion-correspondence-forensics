"""Check A3 queue receipts and compact timing evidence without opening model artifacts."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from core import read, require, sha


def collect(run, config, *, allow_running=False):
    c=read(config); cfgsha=sha(config); jobs=run/'jobs'; attempts=[]; successful={}; failures=[]
    wanted=[(seed,arm) for i,seed in enumerate(c['seeds']) for arm in c['arms'][::(-1 if i%2 else 1)]]
    for seed,arm in wanted:
        name=f'{seed}-{arm}-full'; dest=run/'curves'/f'seed{seed}'/arm
        fail=sorted(jobs.glob(f'{name}-*-failed.json'))
        for q in fail:
            item=read(q)
            require(item['exit']!=0 and item['seed']==seed and item['arm']==arm and item['mode']=='full','Failure identity')
            log=jobs/item['log']; failures.append(dict(**item,receipt_sha256=sha(q),log_sha256=sha(log)))
            attempts.append(item)
        q=jobs/f'{name}.json'
        if not q.exists():continue
        item=read(q); rec_path=dest/'update918/receipt.json'; rec=read(rec_path); done=read(dest/'complete.json'); audit=read(dest/'audit.json')
        require(item['exit']==done['exit_code']==0 and item['seed']==rec['seed']==seed and item['arm']==rec['arm']==arm and item['mode']=='full','Endpoint identity')
        require(call_matches(rec,done,audit,cfgsha) and done['receipts']['918']==audit['receipt_sha256']==sha(rec_path),'Endpoint seal')
        require(audit['plan']['endpoint']==done['stop']==rec['update']==918 and audit['plan']['full_updates']==3230 and audit['plan']['endpoint_tails']==48 and rec['tau_inactive'],'Training endpoint controls')
        successful[seed,arm]=dict(seed=seed,arm=arm,finished_at=done['finished_at'],started_at=rec['started_at'],
                                  receipt_sha256=sha(rec_path),queue_sha256=sha(q),attempt=item['attempt'],
                                  train_s=rec['train_seconds'],initial_sha256=rec['initial_sha256'],
                                  order_sha256=audit['plan']['train_order_sha256'],next_lr=rec['next_lr'],
                                  final_attempt_io_setup_s=audit['io_setup_s'],peak_allocated_bytes=rec['peak_allocated_bytes'],
                                  free_bytes=audit['free_bytes'],queue_wall_s=item['wall_s'],queue_wait_s=item['wait_s'])
        attempts.append(item)
    seen=list(successful)
    require(seen==wanted[:len(seen)],'A3 completions are not a prefix of the alternating schedule')
    for seed in c['seeds']:
        pair=[v for (s,_),v in successful.items() if s==seed]
        if len(pair)==2:
            require(all(pair[0][k]==pair[1][k] for k in ('initial_sha256','order_sha256','next_lr')),'Paired trajectory differed')
    terminal={}
    if not allow_running:
        require(seen==wanted,'A3 matrix incomplete')
        for n in ('first-exit.json','remaining-exit.json'):
            q=read(run/n);require(q['exit']==0 and q['config_sha256']==cfgsha,'Queue exit receipt');terminal[n]=q
        for n in ('recovery-supervisor.exit','final-audit/exit'):
            payload=(run/n).read_text().strip();require(payload.endswith(' 0'),'Analysis or independent audit did not exit successfully');terminal[n]=payload
    wall=sum(q['wall_s'] for q in attempts); wait=sum(q['wait_s'] for q in attempts); train=sum(q['train_s'] for q in successful.values())
    rows=list(successful.values()); out=dict(run=c['run'],config_sha256=cfgsha,completed_new_models=len(rows),
            completed_seed_pairs=len(rows)//2,total_new_models=len(wanted),failures=failures,models=rows,
            total_train_s=train,total_recorded_model_attempt_wall_s=wall,total_recorded_model_attempt_wait_s=wait,
            total_final_attempt_io_setup_s=sum(q['final_attempt_io_setup_s'] for q in rows),terminal=terminal)
    if rows:
        out.update(first_started_at=rows[0]['started_at'],last_model_finished_at=rows[-1]['finished_at'],
                   peak_allocated_bytes=max(q['peak_allocated_bytes'] for q in rows),min_free_bytes=min(q['free_bytes'] for q in rows))
        out['first_start_to_last_seal_s']=(datetime.fromisoformat(rows[-1]['finished_at'])-datetime.fromisoformat(rows[0]['started_at'])).total_seconds()
    return out


def call_matches(receipt, done, audit, config_hash):
    return receipt['config_sha256']==done['config_sha256']==audit['config_sha256']==config_hash and audit['pass_']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('config',type=Path);p.add_argument('--allow-running',action='store_true');a=p.parse_args()
    print(json.dumps(collect(a.run,a.config,allow_running=a.allow_running),indent=2,allow_nan=False))
