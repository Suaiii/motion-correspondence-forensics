"""Read only compact, identity-checked receipts from a live R-016 queue."""
import argparse
from pathlib import Path

from p08_overnight import digest, read, report


def collect(config, code):
    cfg=read(config); base=Path(cfg['run']); hash_=digest(config)
    tasks={}; ready=0; rate={}; needed={}; completed=0
    for s in cfg['seeds']:
        pen={}
        for arm in cfg['arms']:
            dest=base/'curves'/f'seed{s}'/arm
            key=dict(run=cfg['run'], config_sha256=hash_, code_commit=code, seed=s, arm=arm)
            result={}
            def checked(path):
                raw=read(path)
                if any(raw[k]!=v for k,v in key.items()): raise ValueError(f'Unexpected provenance {path}')
                return raw
            pg=dest/'progress.json'
            result['progress']=checked(pg) if pg.exists() else None
            result['completed_checkpoints']={}
            for u in cfg['checkpoints']:
                receipt=dest/f'update{u}'/'receipt.json'
                if receipt.exists():
                    x=checked(receipt)
                    if x['update']!=u:raise ValueError('Checkpoint step differs')
                    result['completed_checkpoints'][str(u)]=dict(**x,receipt_sha256=digest(receipt))
            cp=dest/'complete.json'
            result['complete']=False
            if cp.exists():
                x=checked(cp)
                if x['stop']!=3060 or x['receipts']!={k:v['receipt_sha256'] for k,v in result['completed_checkpoints'].items()}:
                    raise ValueError('Completion edges inconsistent')
                result['complete']=True
                completed+=1
            for p in (result['progress'],):
                if p and p['update']>=918 and p['videos_per_second']:
                    rate.setdefault(arm,[]).append(p['videos_per_second'])
                if not result['complete']:
                    needed[arm]=needed.get(arm,0)+192781-(p['visits'] if p else 0)
            pen[arm]=result
        tasks[str(s)]=pen
        ready+=all(v['complete'] for v in pen.values())
    averages={k:sum(v)/len(v) for k,v in rate.items()}
    wall=sum(v/averages[k] for k,v in needed.items() if k in averages) if set(needed)<=set(averages) else None
    launcher=base/'launcher.exit'; exit_code=int(launcher.read_text().split()[-1]) if launcher.exists() else None
    failure_path=base/'queue_failures.json'
    return dict(run=cfg['run'],code_commit=code,config_sha256=hash_,complete_pairs=ready,complete_arms=completed,
                average_videos_per_second=averages,eta_training_only_seconds=wall,launcher_exit=exit_code,
                failures=read(failure_path) if failure_path.exists() else [],tasks=tasks)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);p.add_argument('commit');p.add_argument('out',type=Path);a=p.parse_args()
    report(a.out,collect(a.config,a.commit))


if __name__=='__main__':main()
