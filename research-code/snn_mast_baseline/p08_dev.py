"""Isolated development only; no scientific release or admission-file writes."""
from pathlib import Path
import fcntl
import json
import subprocess
import sys

from run import digest

ROOT = Path('runs/r016_cache_fix_20261212_exact_grid_v2')
OUT = Path('runs/r016_p08_dev_20261212_v1')
SHA = 'bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7'


def main():
    cache = ROOT / 'cache/dense.pt'
    audit = json.loads((ROOT / 'fixed_audit/summary.json').read_text())['fixed']
    gate = json.loads((ROOT / 'p0_admission.json').read_text())
    if not (audit['exact_grid'] and audit['sampled_rows'] == 70
            and not any(audit['same_index_mismatches'].values())
            and SHA == digest(cache) == gate['cache_sha256'] == audit['cache_sha256']['dense']
            and gate['semantic_pass'] and gate['shortcut_pass'] is False
            and gate['train_rows'] == 1197 and gate['evaluation_rows'] == 3000):
        raise ValueError('unexpected cache or gate record')
    with Path('runs/r016_training_20261201/gpu.lock').open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('DEVELOPMENT ONLY; P0.7 failed; no scientific release', flush=True)
        subprocess.run([sys.executable, '-u', Path(__file__).with_name('train_temporal.py'),
                        cache, OUT / 'short', '--arms', 'statistics', 'semantic', 'i1d1', 'i1d0',
                        '--seed', '17', '--epochs', '10', '--train-repeats-per-epoch', '17',
                        '--max-updates', '100', '--block-rates', '--order-seed', '20017',
                        '--scale', '2', '--lr', '0.0001'], check=True)
    (OUT / 'short.done').write_text('development_only\n')


if __name__ == '__main__':
    main()
