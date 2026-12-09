"""Bounded CPU dispatch for five fixed P5 folds; failure blocks aggregation."""
import concurrent.futures, datetime, json, subprocess, sys
from pathlib import Path

ROOT = Path('/root/autodl-tmp/cvpr27/runs')
OUT = ROOT / 'prelim_p5_readouts_20261125'
INPUT = ROOT / 'p1_wan_native_20261125'

def fold_run(fold):
    with (OUT / f'fold{fold}.log').open('a') as log:
        proc = subprocess.run([sys.executable, str(OUT/'run.py'), '--input', str(INPUT), '--output', str(OUT/'results'), '--fold', str(fold)], stdout=log, stderr=subprocess.STDOUT)
    return {'fold': fold, 'returncode': proc.returncode}

if __name__ == '__main__':
    assert len(list(INPUT.glob('G1-*/*_p5_baseDINOv3.npy'))) == 48, 'All fixed source features required'
    status_path = OUT / 'STATUS.json'
    status = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status':'running', 'device':'CPU', 'workers':3, 'folds':[]}
    status_path.write_text(json.dumps(status, indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fold_run, f) for f in range(5)]):
            status['folds'].append(future.result())
            status_path.write_text(json.dumps(status, indent=2))
    if all(f['returncode'] == 0 for f in status['folds']):
        with (OUT / 'summarize.log').open('w') as log:
            rc = subprocess.run([sys.executable, str(OUT/'summarize.py'), str(OUT/'results')], stdout=log, stderr=subprocess.STDOUT).returncode
        status['summary_returncode'] = rc
        status['status'] = 'complete' if rc == 0 else 'failed_summary'
    else:
        status['status'] = 'failed_fold'
    status['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    status_path.write_text(json.dumps(status, indent=2))
